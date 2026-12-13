# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Direct scene selection, material editing, and one placed radar."""

from dataclasses import replace
from functools import partial

import numpy as np

from . import app as _app
from .scene_editor_interaction import scene_editor_canvas
from .scene_editor_placement import RadarPlacementEditor
from ..geometry import rotation_matrix
from ..scene_editing import RadarPlacement, SceneProject, SCENE_MATERIALS
from ..scene_io import scene_radar_placement
from ..tutorial_support import prepared_room_scene_xml_for_boxes

_POSITION_KEYS = ("x", "y", "z")
_ORIENTATION_KEYS = ("yaw", "pitch", "roll")
_RADAR_AXIS_COLORS = ("#f87171", "#4ade80", "#60a5fa")
_RADAR_AXIS_TEXT_POSITIONS = ("bottom center", "middle left", "top center")


def _scene_editor_plot(pn, **params):
    class SceneEditorPlotly(pn.pane.Plotly):
        priority = 0

        def _send_relayout_msg(self, relayout_data, source_view_id=None):
            # Panel suppresses browser echoes only when the entire event matches.
            # Plotly drops unchanged fields (e.g. scene.aspectratio) before sending
            # the update, so a camera-only subset can escape that check and undo
            # a wheel gesture that is still settling in WebGL.
            received = self._relayout_data
            if received is not None and all(
                key in received and received[key] == value for key, value in relayout_data.items()
            ):
                return
            super()._send_relayout_msg(relayout_data, source_view_id)

    return SceneEditorPlotly(**params)


class SceneEditor(RadarPlacementEditor):
    def __init__(self, context):
        self.context = context
        pn = context.pn
        self.project = self._empty_project()
        self.applied = None
        self.revision = 0
        self._busy_states = None
        self._updating_board = False
        self._syncing_radar_controls = False
        self._upload_revision = 0
        self._apply_revision = 0
        self.selection = {}
        palette = _app._plot_theme_tokens(context.plot_template)
        self.upload = pn.widgets.FileInput(
            label="Scene XML or Blender ZIP",
            accept=".xml,.zip",
            width=260,
            disabled=context.remote_access,
            description="One Mitsuba/Sionna XML and its assets; uploads require a local session.",
        )
        self.reset = pn.widgets.Button(label="Load empty room", color="light", width=150)
        self.object = pn.widgets.Select(label="Scene object", options={})
        self.material = pn.widgets.Select(
            label="Radio material",
            options={
                **{m.replace("_", " ").title(): m for m in SCENE_MATERIALS},
                "Custom parameters": "custom",
            },
        )
        self.scattering = pn.widgets.FloatInput(
            label="Diffuse scattering coefficient", value=0.0, start=0.0, end=1.0, step=0.05
        )
        self.parameters = {
            key: pn.widgets.FloatInput(label=label, value=value, start=start, end=end, step=step)
            for key, label, value, start, end, step in (
                ("relative_permittivity", "Relative permittivity εr", 1.0, 1.0, None, 0.1),
                ("conductivity", "Conductivity [S/m]", 0.0, 0.0, None, 0.01),
                ("thickness", "Thickness [m]", 0.1, 0.000001, None, 0.01),
                ("xpd_coefficient", "Cross-polarization coefficient", 0.0, 0.0, 1.0, 0.05),
            )
        }
        self.assign = pn.widgets.Button(label="Save material", color="primary")
        self.material_status = pn.pane.Markdown("")
        self.radar_name = pn.widgets.TextInput(
            label="Radar name",
            value=self.project.radar.name,
            css_classes=["scene-radar-name"],
        )
        self.hardware = pn.widgets.Select(
            label="Hardware preset",
            options=list(_app.available_ti_boards()),
            value=context.board.value,
        )
        self.pose = {
            key: pn.widgets.FloatInput(
                label=label,
                value=0.0,
                step=0.1,
                sizing_mode="stretch_width",
                min_width=0,
                css_classes=["scene-radar-pose"],
            )
            for key, label in (
                ("x", "Room X [m]"),
                ("y", "Room Y [m]"),
                ("z", "Room Z [m]"),
                ("yaw", "Yaw [deg]"),
                ("pitch", "Pitch [deg]"),
                ("roll", "Roll [deg]"),
            )
        }
        self.save_radar = pn.widgets.Button(label="Done", color="primary")
        self.move_radar = pn.widgets.Toggle(
            label="Drag radar in 3D",
            sizing_mode="stretch_width",
        )
        self.move_hint = pn.pane.Markdown(
            "**Move mode is on.** Drag anywhere in the scene to move the radar in the "
            "room's XY plane. Turn this off to orbit the camera; Close or Escape also exits.",
            visible=False,
        )
        self.use = pn.widgets.Button(label="Apply scene", color="primary", width=140)
        self.enabled = pn.widgets.Checkbox(label="Use Scene Editor configuration", value=False)
        self.status = pn.pane.Markdown("Select a surface or the radar to highlight it.")
        self.preview = _scene_editor_plot(
            pn,
            height=720,
            margin=0,
            sizing_mode="stretch_width",
            config={"displaylogo": False, "scrollZoom": True},
        )
        self.download = pn.widgets.FileDownload(
            callback=self.export,
            filename="hermes-edited-scene.zip",
            label="Download scene and radar",
            color="light",
            width=210,
        )
        self.menu_title = pn.pane.Markdown("")
        self.close_menu = pn.widgets.Button(label="Close", width=70, color="light")
        self.material_menu = pn.Column(
            self.material,
            self.parameters["relative_permittivity"],
            self.parameters["conductivity"],
            self.parameters["thickness"],
            self.scattering,
            self.parameters["xpd_coefficient"],
            self.material_status,
            self.assign,
            visible=False,
            sizing_mode="stretch_width",
        )
        self._init_placement_controls(pn, palette)
        self.radar_menu = pn.Column(
            *self._placement_widgets(pn),
            visible=False,
            sizing_mode="stretch_width",
        )
        inspector = pn.Column(
            pn.Row(self.menu_title, self.close_menu, sizing_mode="stretch_width"),
            self.material_menu,
            self.radar_menu,
            margin=12,
            sizing_mode="stretch_width",
        )
        # ReactiveHTML children have their own shadow roots. Give their native
        # controls explicit theme colors so labels remain readable in the menu.
        field_style = f""":host, label, .bk-input-group > label {{ color: {palette['foreground']} !important; }}
input, select {{
  color: {palette['foreground']} !important;
  background: {palette['background']} !important;
  border-color: {palette['axis']} !important;
}}
"""
        styled = set()
        for widget in (
            self.material,
            self.scattering,
            *self.parameters.values(),
            self.radar_name,
            self.hardware,
            *self.pose.values(),
            *self.placement_controls,
        ):
            for field in (widget, *widget.select(pn.widgets.Widget)):
                if id(field) not in styled:
                    field.stylesheets = [*field.stylesheets, field_style]
                    styled.add(id(field))
        for pane in (
            self.menu_title,
            self.material_status,
            *self.radar_menu.select(pn.pane.Markdown),
        ):
            pane.stylesheets = [
                *pane.stylesheets,
                f":host, p, strong, code {{ color: {palette['foreground']} !important; }}",
            ]
        self.canvas = scene_editor_canvas(
            pn,
            self.preview,
            inspector,
            foreground=palette["foreground"],
            background=palette["background"],
        )
        self.radar_settings = pn.widgets.Button(label="Place radar", width=150)
        self.controls = (
            self.upload,
            self.reset,
            self.object,
            self.material,
            self.scattering,
            *self.parameters.values(),
            self.assign,
            self.radar_name,
            self.hardware,
            *self.pose.values(),
            self.save_radar,
            self.use,
            self.enabled,
            self.download,
            self.radar_settings,
            self.move_radar,
            *self.placement_controls,
        )
        self.toolbar = pn.FlexBox(
            self.upload,
            self.reset,
            self.radar_settings,
            self.use,
            self.download,
            flex_wrap="wrap",
            align_items="end",
            sizing_mode="stretch_width",
            css_classes=["scene-editor-toolbar"],
        )
        self.layout = pn.Column(
            pn.pane.Markdown("## Scene Editor"),
            pn.pane.Markdown(
                "Use **Place radar** to choose a location and facing direction on the floor plan. "
                "Rotate the 3D view freely while placing. Click a surface to highlight it; "
                "Shift + click or right-click opens its material editor. "
                "**Apply scene** sends your saved scene and radar to Dynamic Scenes."
            ),
            self.toolbar,
            self.status,
            self.canvas,
            sizing_mode="stretch_width",
            min_width=0,
            css_classes=["hermes-page"],
        )
        self.upload.param.watch(self.load_upload, "value")
        self.object.param.watch(self.select_object, "value")
        self.material.param.watch(self.on_material_type, "value")
        self.canvas.param.watch(self.on_scene_pick, "gesture")
        self.canvas.param.watch(self.on_radar_drag, "radar_drag")
        self.canvas.param.watch(self.on_viewport_height, "viewport_height")
        self.canvas.param.watch(self.on_menu_open, "menu_open")
        self.move_radar.param.watch(self.on_move_mode, "value")
        for field, widget in {
            "name": self.radar_name,
            "board_model": self.hardware,
            **self.pose,
        }.items():
            widget.param.watch(partial(self.on_radar_change, field), "value")
        self.assign.on_click(self.assign_material)
        self.save_radar.on_click(self.save_placement)
        self.reset.on_click(self.reset_scene)
        self.use.on_click(self.apply)
        self.close_menu.on_click(self.dismiss_menu)
        self.radar_settings.on_click(self.open_radar)
        self._enabled_watcher = self.enabled.param.watch(self.on_enabled, "value")
        context.board.param.watch(self.on_board_change, "value")
        self.refresh_controls()

    def _empty_project(self):
        return SceneProject.load(
            prepared_room_scene_xml_for_boxes(_app.prepared_room_boxes("empty_room")).encode()
        ).with_radar(RadarPlacement(name="Radar", board_model=self.context.board.value))

    def _error(self, exc):
        self.status.object = "**Scene edit failed:** " + _app._safe_markdown_code(str(exc))

    def changed(self):
        self.revision += 1
        pending = self.update_apply_state()
        self.status.object = (
            f"**Unapplied scene** · {len(self.project.objects)} object(s) · one radar. "
            "Apply scene to use these edits in Dynamic Scenes."
            if pending
            else self.applied_status()
        )
        self.render()
        self.persist()

    def applied_status(self):
        return "**Applied** · One radar · " + _app._safe_markdown_code(
            self.project.radar.board_model
        )

    def update_apply_state(self):
        pending = (
            not self.enabled.value
            or self.applied is None
            or self.project.fingerprint() != self.applied.fingerprint()
        )
        self.use.label = "Apply scene" if pending else "Applied"
        self.use.color = "primary" if pending else "default"
        self.use.disabled = (
            self._busy_states is not None or not pending or self._placement_draft is not None
        )
        return pending

    def persist(self):
        if hasattr(self.context, "persist_gui_session"):
            self.context.persist_gui_session()

    def refresh_controls(self):
        self.object.options = {
            f"{obj['name']} ({obj['index'] + 1})": obj["index"] for obj in self.project.objects
        }
        self.object.value = self.selection.get("index", 0) if self.project.objects else None
        self.assign.disabled = not bool(self.project.objects)
        self.select_object(None)
        self.select_radar(None)
        self.render()
        self.update_apply_state()

    def dismiss_menu(self, _event=None):
        self.canvas.menu_open = False

    def on_menu_open(self, event):
        if not event.new:
            self.move_radar.value = False
            self.cancel_placement()

    def open_radar(self, _event=None):
        self.on_scene_pick(_app.SimpleNamespace(new={"kind": "radar", "open_menu": True}))

    def on_move_mode(self, event):
        self.canvas.move_mode = bool(event.new)
        self.move_hint.visible = bool(event.new)
        if event.new:
            self.on_scene_pick(_app.SimpleNamespace(new={"kind": "radar", "open_menu": True}))
            self._fit_radar_view(self.preview.object)
        else:
            self.highlight_selection()

    def radar_pose_key(self):
        radar = self.project.radar
        return _app.json.dumps([radar.position_m, radar.orientation_deg])

    def on_viewport_height(self, event):
        # Keep subsequent live figures at the actual viewport height rather than
        # briefly restoring 720 px when the radar inspector sits below the plot.
        if not 0 < event.new <= self.canvas.height or event.new == self.preview.height:
            return
        self.preview.height = event.new
        self.preview.object.plotly_relayout({"height": event.new})

    def on_radar_drag(self, event):
        payload = getattr(event, "new", {})
        if not isinstance(payload, dict):
            return
        result = {"sequence": payload.get("sequence"), "ok": False}
        try:
            if not self.canvas.editable:
                return
            if payload.get("pose_key") != self.radar_pose_key():
                raise ValueError("Radar placement changed during the drag; try dragging again")
            delta = np.asarray(payload.get("delta_room_m"), dtype=float)
            if delta.shape != (3,) or not np.all(np.isfinite(delta)):
                raise ValueError("Radar drag must contain three finite offsets in metres")
            radar = self.project.radar
            position = np.asarray(radar.position_m) + delta
            self._replace_radar(replace(radar, position_m=tuple(position)))
            self.selection = {"kind": "radar"}
            self.canvas.selection = dict(self.selection)
            if not self.radar_menu.visible:
                self.dismiss_menu()
            self.select_radar(None)
            self.changed()
            result["ok"] = True
        except (TypeError, ValueError) as exc:
            self._error(exc)
        finally:
            self.canvas.radar_drag_result = result

    def on_scene_pick(self, event):
        payload = getattr(event, "new", {})
        if not isinstance(payload, dict) or not self.canvas.editable:
            return
        kind = payload.get("kind")
        if kind == "object":
            index = payload.get("index")
            if type(index) is not int or not 0 <= index < len(self.project.objects):
                return
            self.move_radar.value = False
            self.cancel_placement()
            self.selection = {"kind": kind, "index": index}
            self.object.value = index
            self.select_object(None)
            name = self.project.objects[index]["name"]
        elif kind == "radar":
            self.selection = {"kind": kind}
            self.select_radar(None)
            name = self.project.radar.name
        else:
            return
        self.menu_title.object = "**" + _app.html.escape(name) + "**"
        self.material_menu.visible = kind == "object"
        self.radar_menu.visible = kind == "radar"
        self.canvas.selection = dict(self.selection)
        self.highlight_selection()
        self.canvas.menu_open = bool(payload.get("open_menu"))

    def _reset_draft(self):
        self._placement_draft = None
        self._draft_origin_key = None
        self._floor_source = None
        self._plan_phase = "pick"
        self._radar_undo = []
        self.selection = {}
        self.canvas.selection = {}

    def _replace_project(self, project):
        self.project = project
        self._reset_draft()
        self.dismiss_menu()
        self.refresh_controls()
        self.changed()

    async def load_upload(self, _event):
        cancelled = self.context.scene_import_cancel.is_set
        if self.context.remote_access or not self.upload.value or cancelled():
            return
        self._upload_revision += 1
        revision = self._upload_revision
        raw, filename = self.upload.value, self.upload.filename
        self.status.object = "Loading scene..."
        try:

            def prepare():
                project = SceneProject.load(raw, filename=filename, cancel_check=cancelled)
                try:
                    _app._scene_preview_geometry(project.scene_xml, cancel_check=cancelled)
                except BaseException:
                    if project.scene_xml.owner is not None:
                        project.scene_xml.owner.cleanup()
                    raise
                return project

            project = await _app.asyncio.to_thread(prepare)
            if revision != self._upload_revision or cancelled():
                if project.scene_xml.owner is not None:
                    project.scene_xml.owner.cleanup()
                return
            if scene_radar_placement(project.scene_xml) is None:
                project = project.with_radar(
                    replace(project.radar, board_model=self.context.board.value)
                )
            self._replace_project(project)
        except Exception as exc:
            if revision == self._upload_revision and not cancelled():
                self._error(exc)
        finally:
            # File inputs do not emit a new change for an already selected file.
            # The project owns its extracted assets, so the upload can be cleared
            # after success or failure to allow replacement and retry in place.
            if revision == self._upload_revision and self.upload.value is raw and not cancelled():
                self.upload.clear()
                self.upload.param.update(value=None, filename=None, mime_type=None)

    def reset_scene(self, _event):
        self._upload_revision += 1
        self.upload.clear()
        self.upload.param.update(value=None, filename=None, mime_type=None)
        self._replace_project(self._empty_project())

    def on_material_type(self, _event):
        custom = self.material.value == "custom"
        for key in ("relative_permittivity", "conductivity"):
            self.parameters[key].visible = custom
        self.material_status.object = (
            "Custom permittivity and conductivity stay constant across frequency."
            if custom
            else "ITU presets vary with the simulation's carrier frequency."
        )

    def select_object(self, _event):
        if self.object.value is None or not self.project.objects:
            return
        obj = self.project.objects[int(self.object.value)]
        self.material.value = (
            obj["material"] if obj["material"] in (*SCENE_MATERIALS, "custom") else "concrete"
        )
        self.scattering.value = obj["scattering"]
        for key, widget in self.parameters.items():
            widget.value = obj[key]
        self.on_material_type(None)

    def assign_material(self, _event):
        try:
            self.project = self.project.with_material(
                int(self.object.value),
                self.material.value,
                float(self.scattering.value),
                **{key: widget.value for key, widget in self.parameters.items()},
            )
            self.changed()
            self.dismiss_menu()
        except (TypeError, ValueError) as exc:
            self._error(exc)

    def select_radar(self, _event):
        radar = self.project.radar
        self._syncing_radar_controls = True
        try:
            self.radar_name.value = radar.name
            self.hardware.value = radar.board_model
            for key, value in zip(
                (*_POSITION_KEYS, *_ORIENTATION_KEYS), (*radar.position_m, *radar.orientation_deg)
            ):
                self.pose[key].value = value
        finally:
            self._syncing_radar_controls = False
        self._sync_placement()

    def on_radar_change(self, field, event):
        """Preview valid input without closing the inspector or applying a simulation."""
        if self._syncing_radar_controls or not self.canvas.editable:
            return
        radar = self.project.radar
        try:
            if field in ("name", "board_model"):
                radar = replace(radar, **{field: event.new})
            else:
                keys, attribute = (
                    (_POSITION_KEYS, "position_m")
                    if field in _POSITION_KEYS
                    else (_ORIENTATION_KEYS, "orientation_deg")
                )
                values = list(getattr(radar, attribute))
                values[keys.index(field)] = float(event.new)
                radar = replace(radar, **{attribute: tuple(values)})
        except (TypeError, ValueError):
            # Empty or incomplete numbers are normal while typing. Keep the last
            # valid preview; explicit completion still validates every field.
            return
        if radar != self.project.radar:
            try:
                self._replace_radar(radar)
            except ValueError as exc:
                self._error(exc)
                self.placement_hint.object = "**Cannot place:** " + str(exc)
                return
            if self.selection.get("kind") == "radar":
                self.menu_title.object = "**" + _app.html.escape(radar.name) + "**"
            self.changed()

    def save_placement(self, _event):
        if self._placement_draft is not None:
            self.placement_hint.object = (
                "Press **Place** or **Cancel** before applying or exporting."
            )
            self.status.object = self.placement_hint.object
            return False
        try:
            radar = RadarPlacement(
                self.radar_name.value,
                tuple(self.pose[k].value for k in _POSITION_KEYS),
                tuple(self.pose[k].value for k in _ORIENTATION_KEYS),
                board_model=self.hardware.value,
            )
            if self.project.radar != radar:
                self._replace_radar(radar)
                self.changed()
            self.dismiss_menu()
            return True
        except (TypeError, ValueError) as exc:
            self._error(exc)
            return False

    def on_board_change(self, event):
        if (
            self._updating_board
            or self.context.gui_session_state.get("restoring")
            or self.context.settings_dialog_state["editing"]
        ):
            return
        self.sync_board(event.old, event.new)

    def sync_board(self, previous_board, board):
        if previous_board == board:
            return
        applied_changed = self.applied is not None and self.applied.radar.board_model != board
        draft_changed = self.project.radar.board_model == previous_board
        if applied_changed:
            self.applied = self.applied.with_radar(replace(self.applied.radar, board_model=board))
        if applied_changed or draft_changed:
            self.revision += 1
        if draft_changed:
            self.project = self.project.with_radar(replace(self.project.radar, board_model=board))
            if self.hardware.value == previous_board:
                self._syncing_radar_controls = True
                try:
                    self.hardware.value = board
                finally:
                    self._syncing_radar_controls = False
            self.render()
        self.update_apply_state()

    def render(self):
        geometry = _app._scene_preview_geometry(self.project.scene_xml)
        self._scene_geometry = geometry
        self._refresh_placement_area(geometry)
        radar = self.project.radar
        figure = _app._human_room_scene_figure(
            None,
            self.context.go,
            frame_index=0,
            room_boxes_override=geometry,
            radar_position_m=radar.position_m,
            radar_orientation_deg=radar.orientation_deg,
            title_override="Scene objects and radar",
            plot_template=self.context.plot_template,
        )
        origin = np.asarray(radar.position_m, dtype=float)
        rotation = rotation_matrix(radar.orientation_deg, degrees=True)
        self._annotate_scene_traces(figure, geometry, radar)
        self._add_radar_axes(figure, origin, rotation)
        self._add_placement_proposals(figure, radar)
        self._fit_radar_view(figure)
        figure.update_layout(uirevision="scene-editor", height=self.preview.height, autosize=True)
        figure.layout.scene.uirevision = "scene-editor"
        self.preview.object = figure
        self.canvas.radar_pose = {
            "key": self.radar_pose_key(),
            "position_m": list(radar.position_m),
            "orientation_deg": list(radar.orientation_deg),
            "axis_directions": rotation.T.tolist(),
        }
        self.highlight_selection()
        self._sync_placement()

    def _annotate_scene_traces(self, figure, geometry, radar):
        objects = self.project.objects
        self._object_styles = {}
        self._radar_trace = None
        for trace_index, (trace, obj) in enumerate(zip(figure.data, geometry)):
            index = obj["object_index"]
            details = objects[index]
            trace.meta = {"editor_kind": "object", "object_index": index}
            trace.hovertemplate = (
                "Object: "
                + _app.html.escape(details["name"])
                + "<br>Material: "
                + _app.html.escape(details["material"] or "Unassigned")
                + "<extra></extra>"
            )
            self._object_styles[trace_index] = (index, trace.color, trace.opacity)
        for trace in figure.data[len(geometry) :]:
            trace.meta = {"editor_kind": "radar"}
            trace.hovertemplate = (
                _app.html.escape(radar.name)
                + "<br>Hardware: "
                + radar.board_model
                + "<extra></extra>"
            )
            if trace.name == "Radar":
                trace.text = [radar.name]
                trace.textfont.size = 16
                trace.marker.update(
                    size=15,
                    line={
                        "width": 2,
                        "color": _app._plot_theme_tokens(self.context.plot_template)["foreground"],
                    },
                )
                self._radar_trace = len(geometry)
            elif trace.name == "Radar boresight":
                trace.line.width = 9
                trace.line.color = _RADAR_AXIS_COLORS[0]
                trace.mode = "lines+text"
                trace.text = ["", "+X"]
                trace.textposition = _RADAR_AXIS_TEXT_POSITIONS[0]
                trace.textfont = {"color": _RADAR_AXIS_COLORS[0], "size": 12}

    def _radar_axis_trace(self, axis, origin, end, *, draggable=False):
        color = _RADAR_AXIS_COLORS[axis]
        label = ("boresight", "left", "up")[axis]
        coordinate = _POSITION_KEYS[axis].upper()
        meta = {"editor_kind": "radar"}
        if draggable:
            plane = "normal to board plane" if axis == 0 else "in board plane"
            name = f"Radar +{coordinate} ({label})"
            text = f"+{coordinate} {label}"
            hover = (
                f"Radar +{coordinate} · {label} ({plane})<br>"
                f"Drag along radar {coordinate}<extra></extra>"
            )
            meta["move_axis"] = axis
            style = {
                "mode": "lines+markers+text",
                "marker": {"size": [0, 8], "color": color},
                "visible": False,
            }
        else:
            name = f"Radar {label}"
            text = f"+{coordinate}"
            hover = f"Radar {text}<extra></extra>"
            style = {"mode": "lines+text", "textfont": {"color": color, "size": 12}}
        return self.context.go.Scatter3d(
            x=[origin[0], end[0]],
            y=[origin[1], end[1]],
            z=[origin[2], end[2]],
            line={"width": 8 if draggable else 4, "color": color},
            text=["", text],
            textposition=_RADAR_AXIS_TEXT_POSITIONS[axis],
            name=name,
            meta=meta,
            hovertemplate=hover,
            showlegend=False,
            **style,
        )

    def _add_radar_axes(self, figure, origin, rotation):
        # The base figure already includes the +X boresight.
        for axis in (1, 2):
            end = origin + 0.25 * rotation[:, axis]
            figure.add_trace(self._radar_axis_trace(axis, origin, end))

        span = max(
            np.ptp(getattr(figure.layout.scene, f"{axis}axis").range) for axis in _POSITION_KEYS
        )
        length = max(0.4, 0.12 * span)
        self._gizmo_traces = []
        for axis in range(3):
            end = origin + rotation[:, axis] * length
            self._gizmo_traces.append(len(figure.data))
            figure.add_trace(self._radar_axis_trace(axis, origin, end, draggable=True))

    def _add_placement_proposals(self, figure, radar):
        self._proposal_traces = []
        for mode, name in (("markers", "Proposed radar"), ("lines", "Proposed facing")):
            self._proposal_traces.append(len(figure.data))
            figure.add_trace(
                self.context.go.Scatter3d(
                    x=[radar.position_m[0]],
                    y=[radar.position_m[1]],
                    z=[radar.position_m[2]],
                    mode=mode,
                    marker={"size": 12, "symbol": "diamond", "opacity": 0.65},
                    line={"width": 7},
                    name=name,
                    visible=False,
                    showlegend=False,
                    meta={"editor_kind": "placement_preview"},
                    hoverinfo="skip",
                )
            )

    def _fit_radar_view(self, figure):
        """Expand the view for an outlying radar and any active drag handles."""
        outside = self.placement_area.position_error(self.project.radar.position_m) is not None
        points = []
        for trace in figure.data:
            meta = trace.meta or {}
            if meta.get("editor_kind") != "radar":
                continue
            if "move_axis" in meta and not (self.move_radar.value or outside):
                continue
            points.extend(zip(trace.x, trace.y, trace.z))
        if not points:
            return
        points = np.asarray(points, dtype=float)
        ranges = np.asarray([getattr(figure.layout.scene, f"{a}axis").range for a in "xyz"])
        lower, upper = ranges[:, 0], ranges[:, 1]
        if np.all(points >= lower) and np.all(points <= upper):
            return
        lower = np.minimum(lower, points.min(axis=0) - 0.1)
        upper = np.maximum(upper, points.max(axis=0) + 0.1)
        extent = upper - lower
        figure.update_layout(
            scene={
                **{f"{a}axis": {"range": [lo, hi]} for a, lo, hi in zip("xyz", lower, upper)},
                "aspectmode": "manual",
                "aspectratio": dict(zip("xyz", map(float, extent / np.cbrt(np.prod(extent))))),
            }
        )

    def highlight_selection(self):
        """Restyle the existing traces without replacing the scene or its layout."""
        figure = self.preview.object
        if figure is None:
            return
        indices, colors, opacities = [], [], []
        for trace_index, (object_index, color, opacity) in self._object_styles.items():
            selected = self.selection == {"kind": "object", "index": object_index}
            indices.append(trace_index)
            colors.append("#fbbf24" if selected else color)
            opacities.append(0.7 if selected else opacity)
        if indices:
            figure.plotly_restyle({"color": colors, "opacity": opacities}, indices)
        if self._radar_trace is not None:
            selected = self.selection.get("kind") == "radar"
            color = _app._plot_theme_tokens(self.context.plot_template)["radar_green"]
            figure.plotly_restyle(
                {
                    "marker.color": ["#fbbf24" if selected else color],
                    "marker.size": [18 if selected else 15],
                },
                [self._radar_trace],
            )
        if self._gizmo_traces:
            figure.plotly_restyle(
                {"visible": [self.move_radar.value]},
                self._gizmo_traces,
            )

    def _set_enabled(self, value):
        if self.enabled.value == value:
            return
        # Suppress only the Apply callback. Panel must still update the checkbox.
        self.enabled.param.unwatch(self._enabled_watcher)
        try:
            self.enabled.value = value
        finally:
            self._enabled_watcher = self.enabled.param.watch(self.on_enabled, "value")

    async def apply(self, _event):
        self._apply_revision += 1
        request = self._apply_revision
        if any(self.context.gui_activity_state.values()):
            self.status.object = "Work is running. Apply the scene again after it finishes."
            return False
        if not self.save_placement(None):
            return False
        project = self.project
        run_revision = self.context.human_room_state["revision"]
        settings = (self.context.board.value, self.context.carrier_frequency.value)
        frequency_hz = (
            _app.get_ti_board_spec(project.radar.board_model).design_frequency_hz
            if project.radar.board_model != settings[0]
            else float(settings[1]) * 1e9
        )
        try:
            from ..experiments.human_room import _load_environment_scene

            def validate():
                scene = _load_environment_scene((), scene_xml=project.scene_xml)
                scene.frequency = frequency_hz

            await _app.asyncio.to_thread(validate)
        except Exception as exc:
            if request == self._apply_revision:
                if self.project is project:
                    self._error(exc)
                else:
                    self.status.object = (
                        "The scene changed during validation. Apply the scene again."
                    )
            return False
        if request != self._apply_revision:
            return False
        if (
            any(self.context.gui_activity_state.values())
            or run_revision != self.context.human_room_state["revision"]
        ):
            self.status.object = (
                "Work started during validation. Apply the scene again after it finishes."
            )
            return False
        if settings != (self.context.board.value, self.context.carrier_frequency.value):
            self.status.object = "Radar settings changed during validation. Apply the scene again."
            return False
        if self.project is not project:
            self.status.object = "The scene changed during validation. Apply the scene again."
            return False
        self.applied = project
        self._updating_board = True
        try:
            self.context.board.value = project.radar.board_model
        finally:
            self._updating_board = False
        self._set_enabled(True)
        await self.on_enabled(None)
        if not self.update_apply_state():
            self.status.object = self.applied_status()
        self.context.tabs.active = 1
        self.persist()
        return True

    async def on_enabled(self, event):
        if event is not None and event.new != self.enabled.value:
            return
        if any(self.context.gui_activity_state.values()):
            if event is not None:
                self._set_enabled(bool(event.old))
                if event.new:
                    self.context.pn.state.notifications.warning(
                        "Work is running. Enable the Scene Editor configuration after it finishes.",
                        duration=8000,
                    )
            self.sync_dynamic_controls()
            return
        if event is not None:
            self._apply_revision += 1
        if self.enabled.value and self.applied is None:
            expected_request = self._apply_revision + 1
            await self.apply(None)
            if self.applied is None and self._apply_revision == expected_request:
                self._set_enabled(False)
                self.update_apply_state()
                self.sync_dynamic_controls()
                message = "Could not enable the Scene Editor configuration."
                if self.context.gui_activity_state["dynamic"]:
                    # Keep the simulation's progress visible in the run bar.
                    self.context.pn.state.notifications.warning(
                        f"{message} {self.status.object}", duration=8000
                    )
                else:
                    self.context.human_room_status.object = f"**{message}** {self.status.object}"
            return
        self.update_apply_state()
        self._sync_placement()
        self.sync_dynamic_controls()
        if hasattr(self.context, "refresh_human_room_preview"):
            await self.context.on_human_room_controls(None)
        self.persist()

    def sync_dynamic_controls(self):
        busy = any(self.context.gui_activity_state.values())
        active = self.enabled.value
        self.context.human_room_scene_upload.disabled = (
            active or busy or self.context.remote_access
        )
        self.context.scene_import_retry.disabled = self.context.human_room_scene_upload.disabled
        for widget in (
            self.context.dynamic_radar_yaw,
            self.context.dynamic_radar_pitch,
            self.context.dynamic_radar_roll,
        ):
            widget.disabled = active or busy

    def current_radar(self):
        return self.applied.radar if self.enabled.value and self.applied is not None else None

    def signature(self):
        return self.applied.fingerprint() if self.enabled.value and self.applied else None

    def placement_preferences(self):
        return self.keep_in_room.value, self.snap_grid.value

    def set_busy(self, busy):
        self.canvas.editable = not busy
        if busy:
            self.dismiss_menu()
            self.cancel_placement()
        if busy and self._busy_states is None:
            self._busy_states = _app._lock_widget_disabled_states(self.controls)
        elif not busy and self._busy_states is not None:
            _app._restore_widget_disabled_states(self._busy_states)
            self._busy_states = None
        self.update_apply_state()
        self._sync_placement()
        self.sync_dynamic_controls()

    async def export(self):
        if not self.save_placement(None):
            raise ValueError("Correct the radar placement before exporting")
        project = self.project
        return await _app.asyncio.to_thread(project.to_zip)

    def snapshot(self):
        return {
            "project": self.project,
            "applied": self.applied,
            "enabled": self.enabled.value,
            "keep_in_room": self.keep_in_room.value,
            "snap_grid": self.snap_grid.value,
        }

    def restore(self, snapshot):
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("project"), SceneProject):
            return False
        if self.context.remote_access and snapshot["project"].scene_xml.owner is not None:
            return False
        self.project = snapshot["project"]
        self._upload_revision += 1
        self._apply_revision += 1
        self._reset_draft()
        self._syncing_placement = True
        try:
            self.keep_in_room.value = bool(snapshot.get("keep_in_room", True))
            self.snap_grid.value = bool(snapshot.get("snap_grid", False))
        finally:
            self._syncing_placement = False
        self.applied = snapshot.get("applied")
        self._set_enabled(bool(snapshot.get("enabled")) and self.applied is not None)
        self.revision += 1
        self.dismiss_menu()
        self.refresh_controls()
        self.sync_dynamic_controls()
        return True

    def restore_applied(self, snapshot):
        """Restore simulation inputs without replacing the editor's draft."""
        if not isinstance(snapshot, dict):
            return
        applied = snapshot.get("applied")
        if (
            self.context.remote_access
            and applied is not None
            and applied.scene_xml.owner is not None
        ):
            return
        self._apply_revision += 1
        self.applied = applied
        self._set_enabled(bool(snapshot.get("enabled")) and applied is not None)
        pending = self.update_apply_state()
        self.status.object = (
            "**Unapplied scene** · Apply scene to use the editor's saved draft."
            if pending
            else self.applied_status()
        )
        self.sync_dynamic_controls()
