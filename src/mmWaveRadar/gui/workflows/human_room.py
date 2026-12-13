# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""HumanRoom controls and callbacks for one GUI session."""

from __future__ import annotations

from asyncio import Task
from typing import TYPE_CHECKING

from .. import app as _app
from .base import Workflow
from .contexts import HumanRoomContext
from ...scene_io import scene_radar_placement, SceneLoadingError

if TYPE_CHECKING:
    from ...scene_editing import RadarPlacement


class HumanRoomWorkflow(Workflow[HumanRoomContext]):
    def __init__(self, context: HumanRoomContext):
        super().__init__(context)
        self._scene_raw_upload: object = None
        self._scene_filename: str | None = None
        self._scene_import: bytes | None = None
        self._scene_geometry_source: bytes | None = None
        self._scene_geometry: tuple[dict, ...] = ()
        self._upload_geometry: tuple[dict, ...] = ()
        self._upload_defaults_request: tuple[object, str | None] | None = None
        self._scene_upload_restore_revision = 0
        self._scene_tasks: dict[tuple[int, str | None, bool], Task[tuple[bytes, str | None]]] = {}
        self._scene_failures: dict[bool, tuple[object, str | None, str]] = {}
        self._scene_radar: RadarPlacement | None = None
        self._checking_scene_export = False

    def show_human_room_playing_state(self, playing: bool):
        self.context.human_room_play_pause.label = "Pause" if playing else "Play"
        self.context.human_room_play_pause.description = self.context.human_room_play_pause.label
        self.context.human_room_play_pause.icon = "player-pause" if playing else "player-play"

    def configure_human_room_frame_controls(
        self,
        *,
        last_frame: int,
        selected_frame: int,
        disabled: bool,
        interval_ms: int,
        normal_step: int,
        fast_step: int,
        selected_time_s: float | None = None,
    ):
        self.context.human_room_playback_state["syncing"] = True
        try:
            preview = self.context.human_room_state["preview"]
            times = _app.np.asarray([0.0] if preview is None else preview.mesh_sequence.times)
            duration_s = float(times[-1])
            if selected_time_s is None:
                selected_time_s = float(times[selected_frame])
            selected_time_s = float(_app.np.clip(selected_time_s, 0.0, duration_s))
            self.context.human_room_preview_time.end = duration_s
            self.context.human_room_preview_time.label = f"Preview [s] (max {duration_s:.3f})"
            self.context.human_room_preview_time.value = selected_time_s
            self.context.human_room_frame_counter.value = self.context.human_room_pose_counter(
                selected_time_s
            )
            self.context.human_room_preview_time.disabled = bool(disabled)
            self.context.human_room_player.direction = 0
            self.context.human_room_player.end = int(last_frame)
            self.context.human_room_player.value = int(selected_frame)
            self.context.human_room_player.step = max(int(normal_step), 1)
            self.context.human_room_player.interval = int(interval_ms)
            self.context.human_room_player.disabled = bool(disabled)
            for button in self.context.human_room_transport_buttons:
                button.disabled = bool(disabled)
            self.context.human_room_playback_state["normal_step"] = max(
                int(normal_step),
                1,
            )
            self.context.human_room_playback_state["fast_step"] = max(int(fast_step), 1)
            self.context.show_human_room_playing_state(False)
        finally:
            self.context.human_room_playback_state["syncing"] = False

    def human_room_pose_counter(self, time_s: float) -> str:
        preview = self.context.human_room_state["preview"]
        if preview is None:
            return "t = — s"
        times = preview.mesh_sequence.times
        return f"t = {float(time_s):.3f} / {float(times[-1]):.3f} s"

    def human_room_window_frame_count(
        self,
    ) -> int:
        tx_count = max(len(self.context.tx_antennas.value), 1)
        slow_time_s = (
            float(self.context.chirp_repetition.value)
            * 1e-6
            * (tx_count if self.context.tx_schedule.value == "tdm" else 1)
        )
        return _app.radar_frame_count(
            float(self.context.human_room_start_time.value),
            float(self.context.human_room_end_time.value),
            frame_period_s=float(self.context.frame_period.value) * 1e-3,
            frame_duration_s=int(self.context.num_chirps.value) * slow_time_s,
        )

    def update_human_room_window_summary(self, *_events):
        count = self.context.human_room_window_frame_count()
        if count <= 0:
            self.context.human_room_window_summary.object = (
                "**No radar frame fits.** Make the window at least one frame's chirps long."
            )
            return
        self.context.human_room_window_summary.object = (
            f"**{count}** radar frame{'s' if count != 1 else ''} · "
            f"{float(self.context.frame_period.value):g} ms apart · real-time motion"
        )

    def configure_human_room_window_controls(
        self,
        *,
        duration_s: float,
        reset_window: bool,
        disabled: bool,
    ):
        self.context.human_room_window_state["syncing"] = True
        try:
            frame_period_s = float(self.context.frame_period.value) * 1e-3
            limit = _app._human_room_window_limit(duration_s, frame_period_s)
            previous_start = float(self.context.human_room_start_time.value)
            previous_end = float(self.context.human_room_end_time.value)
            self.context.human_room_start_time.end = limit
            self.context.human_room_end_time.end = limit
            self.context.human_room_end_time.label = f"End [s] (max {limit:.3f})"
            start_s, end_s = _app._human_room_window_values(
                duration_s=duration_s,
                frame_period_s=frame_period_s,
                previous_start=previous_start,
                previous_end=previous_end,
                reset_window=reset_window,
            )
            self.context.human_room_start_time.value = start_s
            self.context.human_room_end_time.value = end_s
            self.context.human_room_start_time.disabled = bool(disabled)
            self.context.human_room_end_time.disabled = bool(disabled)
        finally:
            self.context.human_room_window_state["syncing"] = False
        self.context.update_human_room_window_summary()

    def current_human_room_source(
        self,
    ):
        if self.context.human_room_upload.value:
            payload = _app._validated_upload_payload(
                self.context.human_room_upload.value,
                label="human motion",
                max_bytes=_app._MAX_MOTION_UPLOAD_BYTES,
            )
            _app._preflight_gui_motion_npz(payload)
            return payload, self.context.human_room_upload.filename
        model_dir = _app._effective_smpl_model_dir(
            self.context.human_room_smpl_model_dir.value,
            self.context.default_model_dir,
            remote_access=self.context.remote_access,
        )
        if (
            self.context.default_amass_motion is not None
            and _app.Path(model_dir).expanduser().is_dir()
        ):
            return self.context.default_amass_motion, self.context.default_amass_motion.name
        return None, None

    def on_human_room_upload_filename(self, event):
        self.context.human_room_upload_filename.value = (
            str(event.new)
            if event.new
            else (
                f"Bundled default: {self.context.default_amass_motion.name}"
                if self.context.default_amass_motion is not None
                else "No file selected"
            )
        )

    def current_scene_upload(self):
        """Return the selected upload even if its browser chooser was cleared on error."""
        if self.context.remote_access:
            return None, None
        widget = self.context.human_room_scene_upload
        if widget.value:
            return widget.filename, widget.value
        failure = self._scene_failures.get(True)
        if failure is not None:
            return failure[1], failure[0]
        return None, None

    def restore_scene_upload(self, filename, payload):
        """Replace an upload without treating the saved selection as user input."""
        import param

        self._scene_upload_restore_revision += 1
        self._scene_failures.pop(True, None)
        self._upload_defaults_request = None
        self.context.scene_import_retry.visible = False
        widget = self.context.human_room_scene_upload
        # A programmatic FileInput value cannot populate the browser chooser.
        # Refresh once after the rest of the saved controls have been restored.
        with param.parameterized.discard_events(widget):
            widget.param.update(filename=filename, value=payload, mime_type=None)
        if not payload:
            widget.clear()

    def _selected_scene_input(self):
        editor = getattr(self.context, "scene_editor", None)
        if editor is not None and editor.enabled.value and editor.applied is not None:
            return editor.applied.scene_xml, editor.applied.name, False
        filename, payload = self.current_scene_upload()
        return payload, filename, payload is not None

    def _scene_import_error(self, raw, filename, uploaded):
        failure = self._scene_failures.get(uploaded)
        if failure is not None and failure[0] is raw and failure[1] == filename:
            return failure[2]
        return None

    async def prepare_scene_inputs(self):
        """Import assets and load preview meshes without blocking other sessions."""
        cancel_event = getattr(self.context, "scene_import_cancel", None)
        cancel_check = cancel_event.is_set if cancel_event is not None else None
        if cancel_check is not None and cancel_check():
            raise _app.asyncio.CancelledError
        raw, filename, uploaded = self._selected_scene_input()
        if raw is None:
            self._scene_geometry_source = None
            self._scene_geometry = ()
            return None, None
        if uploaded and raw is self._scene_raw_upload and filename == self._scene_filename:
            self._scene_geometry_source, self._scene_geometry = (
                self._scene_import,
                self._upload_geometry,
            )
            self._apply_upload_defaults(raw, filename)
            return self._scene_import, filename
        if not uploaded and self._scene_geometry_source is raw:
            return raw, filename
        error = self._scene_import_error(raw, filename, uploaded)
        if error is not None:
            raise ValueError(error)

        def prepare():
            if uploaded:
                zipped = _app.Path(filename or "scene.xml").suffix.casefold() == ".zip"
                payload = _app._validated_upload_payload(
                    raw,
                    label="scene ZIP" if zipped else "scene XML",
                    max_bytes=(
                        _app._MAX_SCENE_ZIP_UPLOAD_BYTES
                        if zipped
                        else _app._MAX_SCENE_XML_UPLOAD_BYTES
                    ),
                )
                imported, _ = _app._load_scene_upload(
                    payload,
                    filename=filename,
                    max_xml_bytes=_app._MAX_SCENE_XML_UPLOAD_BYTES,
                    max_zip_bytes=_app._MAX_SCENE_ZIP_UPLOAD_BYTES,
                    cancel_check=cancel_check,
                )
            else:
                imported = raw
            try:
                return (
                    imported,
                    _app._scene_preview_geometry(imported, cancel_check=cancel_check),
                    scene_radar_placement(imported) if uploaded else None,
                )
            except BaseException:
                if uploaded and getattr(imported, "owner", None) is not None:
                    imported.owner.cleanup()
                raise

        key = (id(raw), filename, uploaded)
        task = self._scene_tasks.get(key)
        if task is None:

            async def import_scene():
                try:
                    imported, geometry, radar = await _app.asyncio.to_thread(prepare)
                except Exception as exc:
                    if cancel_check is not None and cancel_check():
                        raise _app.asyncio.CancelledError from exc
                    current, current_name, current_uploaded = self._selected_scene_input()
                    if (
                        raw is current
                        and filename == current_name
                        and uploaded == current_uploaded
                    ):
                        # Keep the diagnostic, not worker tracebacks retaining
                        # unpacked assets and native mesh buffers.
                        self._scene_failures[uploaded] = (raw, filename, str(exc))
                        if uploaded:
                            widget = self.context.human_room_scene_upload
                            if hasattr(widget, "clear"):
                                widget.clear()
                            retry = getattr(self.context, "scene_import_retry", None)
                            if retry is not None:
                                retry.visible = True
                                self.context.human_room_preset.disabled = False
                    raise
                else:
                    if cancel_check is not None and cancel_check():
                        if uploaded and getattr(imported, "owner", None) is not None:
                            imported.owner.cleanup()
                        raise _app.asyncio.CancelledError
                    current, current_name, current_uploaded = self._selected_scene_input()
                    selected = (
                        raw is current
                        and filename == current_name
                        and uploaded == current_uploaded
                    )
                    if selected:
                        self._scene_geometry_source, self._scene_geometry = imported, geometry
                        self._scene_failures.pop(uploaded, None)
                    widget = self.context.human_room_scene_upload
                    if uploaded and raw is widget.value and filename == widget.filename:
                        self._scene_raw_upload, self._scene_filename, self._scene_import = (
                            raw,
                            filename,
                            imported,
                        )
                        self._upload_geometry, self._scene_radar = geometry, radar
                        self._scene_failures.pop(True, None)
                        retry = getattr(self.context, "scene_import_retry", None)
                        if retry is not None:
                            retry.visible = False
                        if selected:
                            self._apply_upload_defaults(raw, filename)
                    return imported, filename
                finally:
                    self._scene_tasks.pop(key, None)

            task = _app.asyncio.create_task(import_scene())
            self._scene_tasks[key] = task
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return await _app.asyncio.shield(task)

    def current_human_room_scene(self):
        raw, filename, uploaded = self._selected_scene_input()
        error = self._scene_import_error(raw, filename, uploaded)
        if error is not None:
            raise ValueError(f"Scene import failed: {error}")
        if not uploaded:
            return raw, filename
        if raw is self._scene_raw_upload and filename == self._scene_filename:
            return self._scene_import, filename
        raise SceneLoadingError(
            "The scene is still loading. Wait for its preview before starting."
        )

    def scene_input_key(self):
        raw, filename, uploaded = self._selected_scene_input()
        return id(raw), filename, uploaded

    def _apply_upload_defaults(self, raw, filename):
        request = self._upload_defaults_request
        if request is None or request[0] is not raw or request[1] != filename:
            return
        self._upload_defaults_request = None
        radar = self._scene_radar
        if radar is None:
            return
        board = getattr(self.context, "board", None)
        if board is not None:
            board.value = radar.board_model
        for field, value in zip(("yaw", "pitch", "roll"), radar.orientation_deg):
            widget = getattr(self.context, f"dynamic_radar_{field}", None)
            if widget is not None:
                widget.value = value

    def current_room_boxes_override(
        self,
    ):
        scene_source, _scene_filename = self.context.current_human_room_scene()
        if scene_source is None:
            return _app.prepared_room_boxes(self.context.human_room_preset.value)
        if scene_source is self._scene_geometry_source:
            return self._scene_geometry
        meshes = getattr(scene_source, "preview_meshes", None)
        if meshes is not None:
            # Restored editor scenes already own loaded meshes. Reuse them;
            # this fallback never opens or decodes assets on the event loop.
            self._scene_geometry_source = scene_source
            self._scene_geometry = _app._scene_xml_boxes(scene_source) + meshes
            return self._scene_geometry
        raise SceneLoadingError("The scene preview is still loading.")

    def sync_human_position_bounds(
        self,
    ):
        limits = _app._human_position_bounds(self.context.current_room_boxes_override())
        self.context.human_room_position_state["syncing"] = True
        try:
            for widget, (lower, upper) in zip(
                (self.context.human_room_x, self.context.human_room_y, self.context.human_room_z),
                limits,
            ):
                value = float(widget.value)
                if lower is not None:
                    value = max(value, lower)
                if upper is not None:
                    value = min(value, upper)
                widget.param.update(start=lower, end=upper, value=value)
        finally:
            self.context.human_room_position_state["syncing"] = False

    def current_motion_cache_key(self, source, filename):
        if isinstance(source, (bytes, bytearray)):
            source_identity = _app.hashlib.sha256(bytes(source)).hexdigest()
        else:
            source_path = _app.Path(source)
            source_identity = (
                str(source_path.resolve()),
                source_path.stat().st_mtime_ns,
                source_path.stat().st_size,
            )
        return (
            filename,
            source_identity,
            str(
                _app.Path(
                    _app._effective_smpl_model_dir(
                        self.context.human_room_smpl_model_dir.value,
                        self.context.default_model_dir,
                        remote_access=self.context.remote_access,
                    )
                )
                .expanduser()
                .resolve()
            ),
        )

    def current_human_position(
        self,
    ):
        if self.context.human_room_position_mode.value == "file":
            return None
        return (
            float(self.context.human_room_x.value),
            float(self.context.human_room_y.value),
            float(self.context.human_room_z.value),
        )

    def current_dynamic_radar_orientation(
        self,
    ):
        editor = getattr(self.context, "scene_editor", None)
        radar = editor.current_radar() if editor is not None else None
        if radar is not None:
            return radar.orientation_deg
        return (
            float(self.context.dynamic_radar_yaw.value),
            float(self.context.dynamic_radar_pitch.value),
            float(self.context.dynamic_radar_roll.value),
        )

    def current_dynamic_radar_position(self):
        editor = getattr(self.context, "scene_editor", None)
        radar = editor.current_radar() if editor is not None else None
        if radar is not None:
            return radar.position_m
        raw, filename, uploaded = self._selected_scene_input()
        if (
            uploaded
            and raw is self._scene_raw_upload
            and filename == self._scene_filename
            and self._scene_radar is not None
        ):
            return self._scene_radar.position_m
        return (0.0, 0.0, 0.0)

    def scene_figure(
        self,
        preview,
        *,
        frame_index=0,
        motion_time_s=None,
        diagnostics=None,
        room_boxes=None,
    ):
        """Build a Dynamic Scenes figure with the active room and radar pose."""
        if room_boxes is None:
            room_boxes = self.context.current_room_boxes_override()
        return _app._human_room_scene_figure(
            preview,
            self.context.go,
            frame_index=frame_index,
            motion_time_s=motion_time_s,
            diagnostics=diagnostics,
            radar_orientation_deg=self.context.current_dynamic_radar_orientation(),
            radar_position_m=self.current_dynamic_radar_position(),
            room_boxes_override=room_boxes,
            plot_template=self.context.plot_template,
        )

    def mark_human_room_stale(self, message: str):
        if (
            self.context.gui_session_state["restoring"]
            or self.context.gui_session_state["restoring_uploads"]
        ):
            return
        if self.context.settings_match_result("dynamic"):
            self.context.refresh_result_validity()
            return
        self.context.human_room_state["result"] = None
        self.context.human_room_state["results"] = {}
        self.context.human_room_state["diagnostics"] = None
        self.context.human_room_state["diagnostic_revision"] += 1
        diagnostic_cancel = self.context.human_room_state.get("diagnostic_cancel_event")
        if diagnostic_cancel is not None:
            diagnostic_cancel.set()
        self.context.human_room_state["diagnostic_cancel_event"] = None
        self.context.gui_session_state["dynamic_cacheable"] = False
        self.context.human_room_download.disabled = True
        self.context.human_room_download_status.visible = False
        self.context.run_human_room_diagnostics_button.disabled = True
        self.context.human_room_diagnostics_status.object = (
            "Run a simulation to enable one-frame solver overlays."
        )
        if self.context.result_records["dynamic"] is None:
            self.context.human_room_results.objects = [self.context.pn.pane.Markdown(message)]
        self.context.persist_gui_session()

    async def refresh_human_room_preview(self, *, mark_stale: bool = True):
        if mark_stale and self.context.gui_session_state["restoring"]:
            return
        self.context.human_room_state["preview_revision"] += 1
        preview_revision = self.context.human_room_state["preview_revision"]
        self.context.human_room_state["preview_loading"] = True
        self.context.run_human_room.disabled = True
        self.context.human_room_player.direction = 0
        try:
            await self._refresh_preview(preview_revision, mark_stale=mark_stale)
        finally:
            if preview_revision == self.context.human_room_state["preview_revision"]:
                self.context.human_room_state["preview_loading"] = False
                self.context.refresh_result_validity()

    async def _refresh_preview(self, preview_revision, *, mark_stale):
        scene_source, scene_filename = await self.prepare_scene_inputs()
        if preview_revision != self.context.human_room_state["preview_revision"]:
            return
        try:
            if self.context.current_human_room_scene()[0] is not scene_source:
                return
        except ValueError:
            return  # A newer upload is being prepared by another refresh.
        self.context.sync_human_position_bounds()
        source, filename = self.context.current_human_room_source()
        self.context.human_room_preset.disabled = scene_source is not None
        if source is None:
            if scene_source is not None:
                await _app.asyncio.to_thread(
                    _app.load_scene_xml,
                    scene_source,
                    filename=scene_filename,
                )
                if preview_revision != self.context.human_room_state["preview_revision"]:
                    return
            self._clear_motion_preview()
            self.context.configure_human_room_window_controls(
                duration_s=0.0,
                reset_window=True,
                disabled=True,
            )
            self.context.human_room_scene.object = self.scene_figure(None)
            if mark_stale:
                self.context.mark_human_room_stale(
                    "Motion input is unavailable; load a valid sequence and "
                    "run the simulation again."
                )
            self.context.human_room_status.object = (
                "**Human motion required.** Upload a pickle-free `.npz`. "
                "Pose-only archives also need a licensed SMPL model directory."
            )
            return
        cache_key = self.context.current_motion_cache_key(source, filename)
        motion_changed = cache_key != self.context.human_room_state["motion_cache_key"]
        if motion_changed:
            self.context.human_room_status.object = (
                "Loading human motion from " f"{_app._safe_markdown_code(filename)}..."
            )
            loaded_motion = await _app.asyncio.to_thread(
                _app.load_amass_motion,
                source,
                filename=filename,
                smpl_model_dir=_app._effective_smpl_model_dir(
                    self.context.human_room_smpl_model_dir.value,
                    self.context.default_model_dir,
                    remote_access=self.context.remote_access,
                ),
            )
            if preview_revision != self.context.human_room_state["preview_revision"]:
                return
            self.context.human_room_state["loaded_motion"] = loaded_motion
            self.context.human_room_state["motion_cache_key"] = cache_key
        preview = await _app.asyncio.to_thread(
            _app.prepare_human_room_preview,
            self.context.human_room_state["loaded_motion"],
            room_preset=self.context.human_room_preset.value,
            scene_xml=scene_source,
            scene_xml_filename=scene_filename,
            human_position_m=self.context.current_human_position(),
            human_yaw_deg=float(self.context.human_room_yaw.value),
            **self.context.current_motion_coordinate_arguments(),
        )
        if preview_revision != self.context.human_room_state["preview_revision"]:
            return
        self.context.human_room_state["preview"] = preview
        self.context.run_human_room.disabled = False
        frame_count = len(preview.mesh_sequence.times)
        last_frame = max(frame_count - 1, 0)
        selected_time_s = float(
            _app.np.clip(
                self.context.human_room_preview_time.value,
                0.0,
                preview.mesh_sequence.times[-1],
            )
        )
        selected_frame = _app._nearest_pose_index(preview.mesh_sequence.times, selected_time_s)
        self.context.configure_human_room_frame_controls(
            last_frame=last_frame,
            selected_frame=selected_frame,
            disabled=frame_count <= 1,
            interval_ms=_app._motion_playback_interval_ms(preview.mesh_sequence.times),
            normal_step=_app._motion_playback_step(preview.mesh_sequence.times),
            fast_step=_app._motion_fast_playback_step(preview.mesh_sequence.times),
            selected_time_s=selected_time_s,
        )
        self.context.configure_human_room_window_controls(
            duration_s=float(preview.mesh_sequence.times[-1]),
            reset_window=motion_changed and mark_stale,
            disabled=False,
        )
        self.context.human_room_scene.object = self.scene_figure(
            preview, frame_index=selected_frame, motion_time_s=selected_time_s
        )
        if mark_stale:
            self.context.mark_human_room_stale(
                "Scene, motion, or radar configuration changed; run the simulation again."
            )
        if self.context.human_room_state["result"] is None:
            self.context.human_room_status.object = (
                f"**READY TO RUN** · "
                f"{_app._safe_markdown_code(preview.source_name)} · "
                f"{frame_count:,} motion frame(s) · "
                f"{preview.mesh_sequence.vertex_count:,} vertices · "
                f"{preview.mesh_sequence.face_count:,} facets · scene "
                f"{_app._safe_markdown_code(preview.scene_source_name)}"
            )
        self.context.refresh_result_validity()

    def update_human_room_floor_status(self, _event=None):
        self.context.human_room_floor_status.object = next(
            (
                trace.meta["floor_status"]
                for trace in self.context.human_room_scene.object.data
                if trace.name == "Below-floor vertices"
            ),
            "Load human motion to check floor placement.",
        )

    def on_human_room_input_change(self, event):
        # This watcher runs before Panel schedules the asynchronous refresh.
        # Programmatic changes still update the rendered widgets during restore.
        if (
            self.context.gui_session_state["restoring"]
            or self.context.gui_session_state["restoring_uploads"]
        ):
            return
        self.context.pn.state.execute(
            _app.partial(
                self.context.on_human_room_controls,
                event,
                restore_revision=self._scene_upload_restore_revision,
            )
        )

    async def on_human_room_controls(self, event, *, restore_revision=None):
        if self.context.gui_session_state["restoring"] or (
            restore_revision is not None
            and restore_revision != self._scene_upload_restore_revision
        ):
            return
        widget = self.context.human_room_scene_upload
        failure = self._scene_failures.get(True)
        if getattr(event, "obj", None) is widget:
            if event.new is not widget.value:
                return
            if not event.new and failure is not None:
                return  # Clearing the chooser after failure keeps the diagnostic active.
            self._scene_failures.pop(True, None)
            self._upload_defaults_request = (event.new, widget.filename) if event.new else None
            self.context.scene_import_retry.visible = False
        elif getattr(event, "obj", None) is self.context.human_room_preset and failure is not None:
            if not widget.value or widget.value is failure[0]:
                self.restore_scene_upload(None, None)
                self.context.persist_gui_uploads()
        expected_revision = self.context.human_room_state["preview_revision"] + 1
        expected_scene = self.scene_input_key()
        try:
            await self.context.refresh_human_room_preview()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if (
                expected_revision != self.context.human_room_state["preview_revision"]
                or expected_scene != self.scene_input_key()
            ):
                return
            self.report_preview_error(exc)

    async def retry_scene_import(self, _event=None):
        failure = self._scene_failures.get(True)
        if failure is None or self.context.human_room_scene_upload.disabled:
            return
        raw, filename, _ = failure
        defaults = self._upload_defaults_request
        self.restore_scene_upload(filename, raw)
        self._upload_defaults_request = defaults
        await self.context.on_human_room_controls(None)
        self.context.persist_gui_uploads()

    def _clear_motion_preview(self):
        self.context.human_room_state.update(
            preview=None, loaded_motion=None, motion_cache_key=None
        )
        self.context.run_human_room.disabled = True
        self.context.configure_human_room_frame_controls(
            last_frame=0,
            selected_frame=0,
            disabled=True,
            interval_ms=100,
            normal_step=1,
            fast_step=1,
        )

    def report_preview_error(self, exc):
        self._clear_motion_preview()
        self.context.mark_human_room_stale(
            "Dynamic inputs could not be loaded; correct them and run the simulation again."
        )
        self.context.human_room_status.object = (
            f"**Dynamic input load failed:** "
            f"{_app._safe_markdown_code(f'{type(exc).__name__}: {exc}')}"
        )
        self.context.pn.state.notifications.error(str(exc), duration=8000)

    def on_human_position_input(self, event):
        if self.context.human_room_position_state["syncing"]:
            return
        self.on_human_room_input_change(event)

    def on_motion_coordinate_change(self, event):
        if self.context.motion_coordinate_state["syncing"]:
            return
        self.context.sync_motion_coordinate_controls()
        if (
            self.context.gui_session_state["restoring"]
            or self.context.settings_dialog_state["editing"]
        ):
            return
        self.on_human_room_input_change(event)

    def diagnostics_for_time(self, time_s: float):
        diagnostics = self.context.human_room_state.get("diagnostics")
        if diagnostics is not None and _app.np.isclose(
            diagnostics.motion_time_s,
            time_s,
            rtol=0.0,
            atol=1e-9,
        ):
            return diagnostics
        return None

    def display_human_room_frame(
        self, frame_index: int, *, motion_time_s: float | None = None, rebuild_scene: bool = False
    ):
        if self.context.human_room_state.get("preview_loading"):
            return
        try:
            geometry = self.context.current_room_boxes_override()
        except ValueError:
            # Preserve the last rendered frame while a replacement imports or
            # after an import error. Its preview owns the previous geometry.
            self.context.human_room_player.direction = 0
            return
        preview = self.context.human_room_state["preview"]
        if motion_time_s is None:
            motion_time_s = (
                0.0 if preview is None else float(preview.mesh_sequence.times[frame_index])
            )
        self.context.human_room_frame_counter.value = self.context.human_room_pose_counter(
            motion_time_s
        )
        frame_diagnostics = self.context.diagnostics_for_time(motion_time_s)
        updated_in_place = (
            not rebuild_scene
            and frame_diagnostics is None
            and (
                _app._update_human_room_scene_frame(
                    self.context.human_room_scene.object,
                    preview,
                    frame_index=int(frame_index),
                    update_title=not bool(self.context.human_room_player.direction),
                    motion_time_s=motion_time_s,
                )
            )
        )
        if not updated_in_place:
            self.context.human_room_scene.object = self.scene_figure(
                preview,
                frame_index=int(frame_index),
                motion_time_s=motion_time_s,
                diagnostics=frame_diagnostics,
                room_boxes=geometry,
            )
        self.context.update_human_room_floor_status()
        diagnostics = self.context.human_room_state.get("diagnostics")
        if diagnostics is not None and frame_diagnostics is None:
            self.context.human_room_diagnostics_status.object = (
                f"Solver overlays are retained for radar frame "
                f"{int(diagnostics.frame_index)} at t = "
                f"{float(diagnostics.motion_time_s):.3f} s; return to that "
                "time or recompute them for the displayed pose."
            )

    def on_human_room_preview_time(self, event):
        if self.context.human_room_playback_state["syncing"]:
            return
        preview = self.context.human_room_state["preview"]
        if preview is None:
            return
        time_s = float(
            _app.np.clip(
                _app.np.nan_to_num(
                    float(event.new or 0.0),
                    nan=0.0,
                    posinf=self.context.human_room_preview_time.end,
                    neginf=0.0,
                ),
                self.context.human_room_preview_time.start,
                self.context.human_room_preview_time.end,
            )
        )
        frame_index = _app._nearest_pose_index(preview.mesh_sequence.times, time_s)
        self.context.human_room_playback_state["syncing"] = True
        try:
            self.context.human_room_preview_time.value = time_s
            self.context.human_room_player.direction = 0
            self.context.human_room_player.step = int(
                self.context.human_room_playback_state["normal_step"]
            )
            self.context.human_room_player.value = frame_index
            self.context.show_human_room_playing_state(False)
        finally:
            self.context.human_room_playback_state["syncing"] = False
        self.context.display_human_room_frame(frame_index, motion_time_s=time_s)

    def on_human_room_player(self, event):
        if self.context.human_room_playback_state["syncing"]:
            return
        preview = self.context.human_room_state["preview"]
        if preview is None:
            return
        frame_index = int(event.new)
        self.context.human_room_playback_state["syncing"] = True
        try:
            self.context.human_room_preview_time.value = float(
                preview.mesh_sequence.times[frame_index]
            )
        finally:
            self.context.human_room_playback_state["syncing"] = False
        self.context.display_human_room_frame(frame_index)

    def on_human_room_player_direction(self, _event):
        if self.context.human_room_playback_state["syncing"]:
            return
        self.context.human_room_playback_state["syncing"] = True
        try:
            self.context.human_room_player.step = int(
                self.context.human_room_playback_state["normal_step"]
            )
            self.context.show_human_room_playing_state(
                bool(self.context.human_room_player.direction)
            )
        finally:
            self.context.human_room_playback_state["syncing"] = False

    def start_fast_human_room_playback(self, direction: int):
        if self.context.human_room_player.disabled:
            return
        self.context.human_room_playback_state["syncing"] = True
        try:
            self.context.human_room_player.step = int(
                self.context.human_room_playback_state["fast_step"]
            )
            self.context.human_room_player.direction = int(_app.np.sign(direction))
            self.context.show_human_room_playing_state(True)
        finally:
            self.context.human_room_playback_state["syncing"] = False

    def start_human_room_playback(self, direction: int):
        if self.context.human_room_player.disabled:
            return
        self.context.human_room_playback_state["syncing"] = True
        try:
            self.context.human_room_player.step = int(
                self.context.human_room_playback_state["normal_step"]
            )
            self.context.human_room_player.direction = int(_app.np.sign(direction))
            self.context.show_human_room_playing_state(True)
        finally:
            self.context.human_room_playback_state["syncing"] = False

    def pause_human_room_playback(
        self,
    ):
        self.context.human_room_playback_state["syncing"] = True
        try:
            self.context.human_room_player.direction = 0
            self.context.human_room_player.step = int(
                self.context.human_room_playback_state["normal_step"]
            )
            self.context.show_human_room_playing_state(False)
        finally:
            self.context.human_room_playback_state["syncing"] = False
        preview = self.context.human_room_state.get("preview")
        figure = self.context.human_room_scene.object
        if preview is not None and figure is not None:
            figure.plotly_relayout(
                {
                    "title.text": _app._human_room_scene_title(
                        preview,
                        int(self.context.human_room_player.value),
                        motion_time_s=float(self.context.human_room_preview_time.value),
                    )
                }
            )

    def step_human_room_frame(self, offset: int):
        if self.context.human_room_player.disabled:
            return
        self.context.pause_human_room_playback()
        next_frame = int(
            _app.np.clip(
                int(self.context.human_room_player.value) + int(offset),
                int(self.context.human_room_player.start),
                int(self.context.human_room_player.end),
            )
        )
        self.context.human_room_player.value = next_frame

    def on_human_room_previous_frame(self, _event):
        self.context.step_human_room_frame(-1)

    def on_human_room_reverse(self, _event):
        self.context.start_human_room_playback(-1)

    def on_human_room_fast_reverse(self, _event):
        self.context.start_fast_human_room_playback(-1)

    def on_human_room_fast_forward(self, _event):
        self.context.start_fast_human_room_playback(1)

    def on_human_room_play_pause(self, _event):
        if self.context.human_room_player.direction:
            self.context.pause_human_room_playback()
        else:
            self.context.start_human_room_playback(1)

    def on_human_room_next_frame(self, _event):
        self.context.step_human_room_frame(1)

    def on_dynamic_radar_preview_change(self, _event):
        if (
            self.context.gui_session_state["restoring"]
            or self.context.settings_dialog_state["editing"]
        ):
            return
        try:
            geometry = self.context.current_room_boxes_override()
        except ValueError:
            # The pending scene refresh will use the newest radar settings.
            return
        preview = self.context.human_room_state["preview"]
        self.context.human_room_scene.object = self.scene_figure(
            preview,
            frame_index=int(self.context.human_room_player.value),
            motion_time_s=float(self.context.human_room_preview_time.value),
            room_boxes=geometry,
        )
        self.context.mark_human_room_stale(
            "Radar configuration changed; start the simulation again."
        )

    def on_human_run_option_change(self, _event):
        self.context.mark_human_room_stale(
            "Simulation options changed; start the simulation again."
        )

    def on_human_room_window_change(self, event):
        if self.context.human_room_window_state["syncing"]:
            return
        self.context.human_room_window_state["syncing"] = True
        try:
            start_s = float(self.context.human_room_start_time.value)
            end_s = float(self.context.human_room_end_time.value)
            frame_period_s = float(self.context.frame_period.value) * 1e-3
            if start_s > end_s:
                if event.obj is self.context.human_room_start_time:
                    self.context.human_room_end_time.value = min(
                        start_s + frame_period_s,
                        float(self.context.human_room_end_time.end),
                    )
                else:
                    self.context.human_room_start_time.value = max(
                        end_s - frame_period_s,
                        0.0,
                    )
        finally:
            self.context.human_room_window_state["syncing"] = False
        self.context.update_human_room_window_summary()
        self.context.on_human_run_option_change(event)

    def _run_arguments(
        self, filename, scene_source, scene_filename, cancel_event, publish_progress
    ):
        """Collect the motion, scene, radar and solver controls for a run."""
        return dict(
            human_motion=self.context.human_room_state["loaded_motion"],
            human_motion_filename=filename,
            smpl_model_dir=_app._effective_smpl_model_dir(
                self.context.human_room_smpl_model_dir.value,
                self.context.default_model_dir,
                remote_access=self.context.remote_access,
            ),
            room_preset=self.context.human_room_preset.value,
            scene_xml=scene_source,
            scene_xml_filename=scene_filename,
            human_position_m=self.context.current_human_position(),
            human_yaw_deg=float(self.context.human_room_yaw.value),
            **self.context.current_motion_coordinate_arguments(),
            radar_orientation_deg=self.context.current_dynamic_radar_orientation(),
            radar_position_m=self.current_dynamic_radar_position(),
            board_model=self.context.board.value,
            carrier_frequency_hz=float(self.context.carrier_frequency.value) * 1e9,
            slope_hz_per_s=float(self.context.chirp_slope.value) * 1e12,
            chirp_duration_s=float(self.context.chirp_duration.value) * 1e-6,
            chirp_repetition_time_s=float(self.context.chirp_repetition.value) * 1e-6,
            sampling_frequency_hz=float(self.context.sampling_frequency.value) * 1e6,
            adc_mode=self.context.adc_sampling_mode.value,
            if_bandwidth_hz=self.context.adc_if_bandwidth.value * 1e6 or None,
            num_adc_samples=int(self.context.num_adc_samples.value),
            num_chirps_per_frame=int(self.context.num_chirps.value),
            frame_period_s=float(self.context.frame_period.value) * 1e-3,
            tx_schedule=str(self.context.tx_schedule.value),
            selected_tx_indices=tuple(self.context.tx_antennas.value),
            selected_rx_indices=tuple(self.context.rx_antennas.value),
            antenna_pattern_mode=self.context.antenna_pattern.value,
            cosine_3db_beamwidth_deg=float(self.context.cosine_3db_beamwidth.value),
            rt_human_diffuse_coefficient=float(self.context.human_room_diffuse.value),
            motion_start_s=float(self.context.human_room_start_time.value),
            motion_end_s=float(self.context.human_room_end_time.value),
            array_model=str(self.context.array_model.value),
            **_app._array_group_arguments(
                str(self.context.array_model.value),
                self.context.array_tx_groups.value,
                self.context.array_rx_groups.value,
            ),
            hybrid_coupling=bool(self.context.hybrid_coupling.value),
            hybrid_reflector_cutoff_db=float(self.context.hybrid_reflector_cutoff.value),
            hybrid_max_reflectors=int(self.context.hybrid_max_reflectors.value),
            hybrid_calibration=str(self.context.hybrid_calibration.value),
            rt_samples_per_source=int(self.context.rt_samples.value),
            rt_max_paths_per_source=int(self.context.rt_path_cap.value),
            rt_max_depth=int(self.context.rt_depth.value),
            rt_human_bounces=str(self.context.rt_human_bounces.value),
            rt_refresh_frames=int(self.context.rt_refresh.value),
            rt_visibility_refresh_frames=int(self.context.rt_visibility_refresh.value),
            rt_visibility_fade_frames=int(self.context.rt_visibility_fade.value),
            po_refresh_frames=int(self.context.po_refresh.value),
            po_refresh_on_phase_error_rad=float(self.context.po_phase_error.value),
            po_refresh_on_area_fraction=float(self.context.po_area_fraction.value),
            po_refresh_on_normal_deg=float(self.context.po_normal_deg.value),
            po_visibility_refresh_frames=int(self.context.po_visibility_refresh.value),
            po_visibility_fade_frames=int(self.context.po_visibility_fade.value),
            po_visibility_samples_per_face=int(self.context.po_visibility_samples.value),
            po_adaptive_visibility_sampling=bool(self.context.po_adaptive_visibility.value),
            po_adaptive_visibility_edge_margin=float(self.context.po_visibility_edge_margin.value),
            po_integration_mode=self.context.po_integration_mode.value,
            po_wideband_integration=self.context.po_wideband.value,
            po_quadrature_phase_span_scale_rad=float(self.context.po_phase_span.value),
            po_curvature_error_rad=float(self.context.po_curvature.value),
            po_quadrature_max_refinement_depth=int(self.context.po_refinement_depth.value),
            po_quadrature_max_subfaces_per_parent=int(self.context.po_subface_cap.value),
            compute_backend="auto",
            cancel_check=cancel_event.is_set,
            progress_callback=publish_progress,
        )

    async def export_human_room_bundle(self):
        state = self.context.human_room_state
        result = state["result"]
        notice = self.context.human_room_download_status
        try:
            if state.get("export_error"):
                raise ValueError(f"Bundle export unavailable. {state['export_error']}")
            if self.context.human_room_download.disabled or result is None:
                raise ValueError("No bundle is available for the current simulation settings.")
            payload = await _app.asyncio.to_thread(
                _app._human_room_export, result, solver_results=dict(state["results"])
            )
        except Exception as exc:
            if state["result"] is result:
                notice.object = "**Bundle download failed.** " + _app._safe_markdown_code(str(exc))
                notice.visible = True
            raise
        if state["result"] is result:
            notice.visible = False
        return payload

    def _present_run_results(self, results, run_settings, export_error, status=None):
        primary_solver = "hybrid_po" if "hybrid_po" in results else next(iter(results))
        result = results[primary_solver]
        if status is None:
            runtime_summary = " · ".join(
                f"{_app._SOLVER_LABELS[solver]} {item.runtime_s:.2f} s"
                for solver, item in results.items()
            )
            status = (
                f"**SIMULATION READY** · {len(results)} solver(s) · "
                f"ADC `{tuple(result.adc.shape)}` · {runtime_summary}"
            )
        if export_error:
            status += "\n\n**Bundle export unavailable.** " + _app._safe_markdown_code(
                export_error
            )
        self.context.human_room_state.update(
            result=result, results=dict(results), export_error=export_error
        )
        self.context.human_room_download_status.visible = False
        self.context.gui_session_state["dynamic_cacheable"] = True
        self.context.human_room_results.objects = [
            _app._human_room_results_view(
                results, self.context.pn, self.context.go, plot_template=self.context.plot_template
            )
        ]
        self.context.human_room_status.object = status
        self.context.human_room_diagnostics_status.object = (
            "Choose a preview time within a completed solver's simulated window, "
            "then show solver overlays."
        )
        self.context.remember_result_settings("dynamic", run_settings)
        self.context.persist_gui_session()

    def _end_incomplete_run(self, status, completed, empty_message, *, run_settings, export_error):
        if completed:
            self._present_run_results(completed, run_settings, export_error, status)
            return
        self.context.human_room_status.object = status
        if self.context.result_records["dynamic"] is None:
            self.context.human_room_results.objects = [
                self.context.pn.pane.Markdown(empty_message)
            ]
        self.context.persist_gui_session()

    async def on_run_human_room(self, _event):
        if (
            self._checking_scene_export
            or self.context.human_room_state["running"]
            or self.context.gui_activity_state["dynamic"]
        ):
            return
        try:
            scene_source, scene_filename = self.context.current_human_room_scene()
            if self.context.human_room_state.get("preview_loading"):
                raise SceneLoadingError(
                    "Inputs are still loading. Wait for the preview before starting."
                )
        except SceneLoadingError as exc:
            self.context.human_room_status.object = "**Still loading:** " + str(exc)
            return
        except Exception as exc:
            self.context.human_room_status.object = (
                "**Scene input unavailable:** " + _app._safe_markdown_code(str(exc))
            )
            return
        source, filename = self.context.current_human_room_source()
        if source is None:
            self.context.human_room_status.object = (
                "**Human motion required.** Upload an `.npz` first."
            )
            return
        selected_solvers = tuple(
            solver
            for solver in _app.SOLVERS
            if self.context.human_room_solver_checkboxes[solver].value
        )
        if not selected_solvers:
            self.context.human_room_status.object = (
                "**Solver required.** Select at least one solver."
            )
            return
        if self.context.human_room_window_frame_count() <= 0:
            self.context.human_room_status.object = (
                "**Motion window too short.** Make the window from Start to "
                "End at least one radar frame's chirps long."
            )
            return
        self._checking_scene_export = True
        preflight_states = ()
        export_error = None
        request_revision = self.context.human_room_state["revision"]
        try:
            run_settings = self.context.capture_result_settings("dynamic")
            self.context.set_gui_activity("dynamic", True)
            preflight_states = _app._lock_widget_disabled_states(
                (
                    *self.context.human_room_run_input_widgets,
                    self.context.run_human_room,
                    self.context.theme_button,
                )
            )
            try:
                await _app.asyncio.to_thread(_app.validate_scene_export, scene_source)
            except Exception as exc:
                export_error = str(exc) or type(exc).__name__
            if request_revision != self.context.human_room_state["revision"]:
                return
            if self.context.current_human_room_scene()[0] is not scene_source:
                raise ValueError(
                    "The scene changed during validation. Start the simulation again."
                )
            if (
                run_settings["fingerprint"]
                != self.context.capture_result_settings("dynamic")["fingerprint"]
            ):
                raise ValueError("Inputs changed during validation. Start the simulation again.")
        except Exception as exc:
            self.context.human_room_status.object = (
                "**Unable to start simulation.** " + _app._safe_markdown_code(str(exc))
            )
            self.context.pn.state.notifications.error(str(exc), duration=8000)
            return
        finally:
            self._checking_scene_export = False
            _app._restore_widget_disabled_states(preflight_states)
            if self.context.gui_activity_state["dynamic"]:
                self.context.set_gui_activity("dynamic", False)
        if export_error:
            self.context.pn.state.notifications.warning(
                "Simulation can run, but bundle export is unavailable: " + export_error,
                duration=10000,
            )
        self.context.human_room_state["revision"] += 1
        revision = self.context.human_room_state["revision"]
        self.context.mark_human_room_stale(
            "Simulation is in progress; completed products will appear here."
        )
        cancel_event = _app.threading.Event()
        self.context.human_room_state["cancel_event"] = cancel_event
        self.context.human_room_state["running"] = True
        self.context.human_room_state["diagnostics"] = None
        self.context.run_human_room_diagnostics_button.disabled = True
        self.context.human_room_diagnostics_status.object = (
            "Solver overlays will be available after the simulation finishes."
        )
        self.context.run_human_room.disabled = True
        self.context.stop_human_room.disabled = False
        self.context.stop_human_room.color = "danger"
        self.context.set_gui_activity("dynamic", True)
        self.context.human_room_scene.loading = True
        self.context.human_room_results.loading = True
        completed_results = {}
        progress_events = _app.queue.SimpleQueue()
        selected_frame_count = self.context.human_room_window_frame_count()

        def publish_progress(event):
            # Facet callbacks remain available to the experiment diagnostics;
            # the running display advances only with solver/frame/chirp events.
            if "stage" not in event:
                progress_events.put(dict(event))

        def refresh_progress_status():
            latest = None
            while True:
                try:
                    latest = progress_events.get_nowait()
                except _app.queue.Empty:
                    break
            if latest is None:
                return
            status = _app._human_room_running_status(latest)
            if self.context.human_room_status.object != status:
                self.context.human_room_status.object = status

        self.context.human_room_status.object = (
            "Running "
            + ", ".join(_app._SOLVER_LABELS[solver] for solver in selected_solvers)
            + "..."
        )
        run_input_states = _app._lock_widget_disabled_states(
            self.context.human_room_run_input_widgets
        )
        try:
            cache_key = self.context.current_motion_cache_key(source, filename)
            if cache_key != self.context.human_room_state["motion_cache_key"]:
                self.context.human_room_state["loaded_motion"] = await _app.asyncio.to_thread(
                    _app.load_amass_motion,
                    source,
                    filename=filename,
                    smpl_model_dir=_app._effective_smpl_model_dir(
                        self.context.human_room_smpl_model_dir.value,
                        self.context.default_model_dir,
                        remote_access=self.context.remote_access,
                    ),
                )
                self.context.human_room_state["motion_cache_key"] = cache_key
            run_arguments = self._run_arguments(
                filename,
                scene_source,
                scene_filename,
                cancel_event,
                publish_progress,
            )

            def run_selected_solvers():
                for solver in selected_solvers:
                    if cancel_event.is_set():
                        raise InterruptedError("Simulation cancelled by user")
                    publish_progress(
                        {
                            "solver": solver,
                            "frame_index": 0,
                            "num_frames": selected_frame_count,
                        }
                    )
                    completed_results[solver] = _app.run_human_room_experiment(
                        solver=solver,
                        **run_arguments,
                    )
                return completed_results

            worker_task = _app.asyncio.create_task(_app.asyncio.to_thread(run_selected_solvers))
            while not worker_task.done():
                refresh_progress_status()
                await _app.asyncio.sleep(0.15)
            refresh_progress_status()
            results = await worker_task
            if revision == self.context.human_room_state["revision"]:
                self._present_run_results(results, run_settings, export_error)
        except InterruptedError:
            if revision == self.context.human_room_state["revision"]:
                status = "**STOPPED** · The simulation stopped at a safe solver boundary."
                if completed_results:
                    status += f" Kept results from {len(completed_results)} completed solver(s)."
                self._end_incomplete_run(
                    status,
                    completed_results,
                    "The simulation was stopped before any mode "
                    "completed. Start again to generate results.",
                    run_settings=run_settings,
                    export_error=export_error,
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if revision == self.context.human_room_state["revision"]:
                status = (
                    "**Simulation failed:** "
                    f"{_app._safe_markdown_code(f'{type(exc).__name__}: {exc}')}"
                )
                self.context.pn.state.notifications.error(str(exc), duration=8000)
                self._end_incomplete_run(
                    status,
                    completed_results,
                    "The simulation failed. Correct the settings and start again.",
                    run_settings=run_settings,
                    export_error=export_error,
                )
        finally:
            _app._restore_widget_disabled_states(run_input_states)
            if revision == self.context.human_room_state["revision"]:
                self.context.run_human_room.disabled = (
                    self.context.human_room_state["loaded_motion"] is None
                )
                self.context.stop_human_room.disabled = True
                self.context.stop_human_room.color = "light"
                self.context.human_room_state["running"] = False
                self.context.set_gui_activity("dynamic", False)
                self.context.human_room_state["cancel_event"] = None
                self.context.human_room_scene.loading = False
                self.context.human_room_results.loading = False
                self.context.refresh_result_validity()

    def on_stop_human_room(self, _event):
        cancel_event = self.context.human_room_state.get("cancel_event")
        diagnostic_cancel = self.context.human_room_state.get("diagnostic_cancel_event")
        if cancel_event is not None:
            cancel_event.set()
        if diagnostic_cancel is not None:
            diagnostic_cancel.set()
        if cancel_event is None and diagnostic_cancel is None:
            return
        self.context.stop_human_room.disabled = True
        self.context.human_room_status.object = (
            "**STOPPING** · Waiting for the current RT/PO kernel to reach a safe boundary."
        )

    async def on_run_human_room_diagnostics(self, _event):
        if self.context.human_room_state["running"] or self.context.gui_activity_state["dynamic"]:
            return
        results = self.context.human_room_state.get("results", {})
        if not results:
            self.context.human_room_diagnostics_status.object = (
                "Run a simulation before requesting solver overlays."
            )
            return
        source_frame = int(self.context.human_room_player.value)
        displayed_time_s = float(self.context.human_room_preview_time.value)
        representative = (
            results.get("hybrid_po") or results.get("rt") or next(iter(results.values()))
        )
        preview = self.context.human_room_state.get("preview")
        if preview is None:
            self.context.human_room_diagnostics_status.object = (
                "Load the motion again to choose a pose for solver overlays."
            )
            return
        radar_frame = _app._radar_frame_for_motion_time(
            representative,
            displayed_time_s,
        )
        if radar_frame is None:
            scene_parameters = representative.manifest.scene.parameters
            self.context.human_room_diagnostics_status.object = (
                f"Displayed time {displayed_time_s:.3f} s is outside the "
                "simulated window "
                f"{float(scene_parameters['motion_start_s']):.3f}–"
                f"{float(scene_parameters['motion_end_s']):.3f} s."
            )
            return
        radar_frame_time_s = _app._radar_frame_motion_time(
            representative,
            radar_frame,
        )
        include_rt = "rt" in results
        include_po = bool({"po", "hybrid_po"}.intersection(results))
        self.context.human_room_state["diagnostic_revision"] += 1
        diagnostic_revision = self.context.human_room_state["diagnostic_revision"]
        requested_top_k = int(self.context.human_room_diagnostic_top_k.value)
        result_identity = tuple((mode, id(result)) for mode, result in results.items())
        cancel_event = _app.threading.Event()
        self.context.human_room_state["diagnostic_cancel_event"] = cancel_event
        self.context.run_human_room_diagnostics_button.disabled = True
        self.context.human_room_diagnostic_top_k.disabled = True
        self.context.human_room_preview_time.disabled = True
        self.context.run_human_room.disabled = True
        self.context.stop_human_room.disabled = False
        self.context.set_gui_activity("dynamic", True)
        self.context.human_room_scene.loading = True
        included = " and ".join(
            label
            for enabled, label in (
                (include_rt, "RT rays"),
                (include_po, "PO face power"),
            )
            if enabled
        )
        self.context.human_room_diagnostics_status.object = (
            f"Computing {included} for radar frame {radar_frame} "
            f"(t = {radar_frame_time_s:.3f} s)..."
        )
        try:
            diagnostics = await _app.asyncio.to_thread(
                _app.run_human_room_diagnostics,
                representative,
                frame_index=radar_frame,
                top_k=requested_top_k,
                include_rt=include_rt,
                include_po=include_po,
                cancel_check=cancel_event.is_set,
            )
            current_identity = tuple(
                (mode, id(result))
                for mode, result in self.context.human_room_state.get("results", {}).items()
            )
            if (
                diagnostic_revision == self.context.human_room_state["diagnostic_revision"]
                and result_identity == current_identity
                and displayed_time_s == float(self.context.human_room_preview_time.value)
                and requested_top_k == int(self.context.human_room_diagnostic_top_k.value)
            ):
                self.context.human_room_state["diagnostics"] = diagnostics
                overlay_time_s = float(diagnostics.motion_time_s)
                if overlay_time_s != displayed_time_s:
                    # Show the interpolated pose the overlays were computed for.
                    self.context.human_room_preview_time.value = overlay_time_s
                else:
                    self.context.display_human_room_frame(
                        source_frame, motion_time_s=overlay_time_s
                    )
                summary = []
                if diagnostics.rt is not None:
                    summary.append(f"{diagnostics.rt.selected_path_indices.size} top RT " "ray(s)")
                if diagnostics.po is not None:
                    summary.append(f"{diagnostics.po.visible_face_count:,} visible PO " "face(s)")
                self.context.human_room_diagnostics_status.object = (
                    f"**OVERLAYS READY** · radar frame {radar_frame} · "
                    f"t = {radar_frame_time_s:.3f} s · " + " · ".join(summary)
                )
                self.context.persist_gui_session()
        except InterruptedError:
            if diagnostic_revision == self.context.human_room_state["diagnostic_revision"]:
                self.context.human_room_diagnostics_status.object = (
                    "**STOPPED** · Solver overlay computation was cancelled."
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if diagnostic_revision == self.context.human_room_state["diagnostic_revision"]:
                self.context.human_room_diagnostics_status.object = (
                    f"**Overlay computation failed:** "
                    f"{_app._safe_markdown_code(f'{type(exc).__name__}: {exc}')}"
                )
                self.context.pn.state.notifications.error(str(exc), duration=8000)
        finally:
            self.context.human_room_state["diagnostic_cancel_event"] = None
            self.context.run_human_room_diagnostics_button.disabled = not bool(
                self.context.human_room_state.get("results")
            )
            self.context.human_room_diagnostic_top_k.disabled = False
            current_preview = self.context.human_room_state.get("preview")
            self.context.human_room_preview_time.disabled = (
                current_preview is None or len(current_preview.mesh_sequence.times) <= 1
            )
            self.context.run_human_room.disabled = False
            self.context.stop_human_room.disabled = True
            self.context.set_gui_activity("dynamic", False)
            self.context.human_room_scene.loading = False
