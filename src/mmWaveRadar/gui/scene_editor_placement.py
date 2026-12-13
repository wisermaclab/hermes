# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Preview, confirm and undo radar placement from a fixed floor plan."""

from dataclasses import replace
import math

import numpy as np

from ..scene_placement import scene_placement_area
from .scene_editor_plan import radar_floor_plan


class RadarPlacementEditor:
    def _init_placement_controls(self, pn, palette):
        self._placement_draft = None
        self._draft_origin_key = None
        self._plan_phase = "pick"
        self._floor_source = None
        self._radar_undo = []
        self._syncing_placement = False
        self.placement_area = None
        self.floor_plan = radar_floor_plan(
            pn,
            foreground=palette["foreground"],
            background=palette["background"],
        )
        self.placement_hint = pn.pane.Markdown(
            "Click a location, then a direction. Enter confirms; Escape cancels.",
            margin=(4, 0),
            sizing_mode="stretch_width",
        )
        self.radar_height = pn.widgets.EditableFloatSlider(
            label="Height above floor [m]",
            start=0.025,
            end=3.0,
            step=0.01,
            value=1.035,
            sizing_mode="stretch_width",
            css_classes=["scene-radar-height"],
        )
        self.keep_in_room = pn.widgets.Toggle(
            label="Keep inside room",
            value=True,
            color="primary",
            width=145,
            margin=(5, 0),
        )
        self.snap_grid = pn.widgets.Toggle(
            label="Snap to 5 cm grid",
            value=False,
            width=150,
            margin=(5, 0),
        )
        self.confirm_radar = pn.widgets.Button(
            label="Place", color="primary", width=85, disabled=True
        )
        self.cancel_radar = pn.widgets.Button(label="Cancel", width=75, disabled=True)
        self.undo_radar = pn.widgets.Button(label="Undo move", width=105, disabled=True)
        self.placement_advanced = pn.Column(
            pn.Column(
                pn.pane.Markdown("**Name and hardware**", margin=(8, 0, 0, 0)),
                self.radar_name,
                self.hardware,
                margin=0,
            ),
            pn.Column(
                pn.pane.Markdown("**Exact coordinates & 3D drag**", margin=(8, 0, 0, 0)),
                self.move_radar,
                self.move_hint,
                pn.Row(*(self.pose[k] for k in ("x", "y", "z")), sizing_mode="stretch_width"),
                pn.Row(
                    *(self.pose[k] for k in ("yaw", "pitch", "roll")),
                    sizing_mode="stretch_width",
                ),
                pn.pane.Markdown(
                    "3D drag is optional. Turn it off to orbit anywhere in the scene."
                ),
                self.save_radar,
                margin=0,
            ),
            sizing_mode="stretch_width",
            margin=0,
        )
        self.placement_controls = (
            self.radar_height,
            self.keep_in_room,
            self.snap_grid,
            self.confirm_radar,
            self.cancel_radar,
            self.undo_radar,
        )
        self.floor_plan.param.watch(self.on_plan_gesture, "gesture")
        self.radar_height.param.watch(self.on_height_change, "value")
        self.keep_in_room.param.watch(self.on_placement_options, "value")
        self.snap_grid.param.watch(self.on_placement_options, "value")
        self.confirm_radar.on_click(self.confirm_placement)
        self.cancel_radar.on_click(self.cancel_placement)
        self.undo_radar.on_click(self.undo_placement)

    def _placement_widgets(self, pn):
        return (
            self.floor_plan,
            self.placement_hint,
            self.radar_height,
            pn.Row(self.keep_in_room, self.snap_grid, sizing_mode="stretch_width"),
            pn.Row(self.confirm_radar, self.cancel_radar, self.undo_radar),
            pn.pane.Markdown("Arrow keys: 5 cm · Shift + arrows: 1 cm", margin=(0, 0, 4, 0)),
            self.placement_advanced,
        )

    def _refresh_placement_area(self, geometry):
        source = getattr(self.project.scene_xml, "geometry_key", self.project.scene_xml)
        if self._floor_source is source:
            return
        area = scene_placement_area(geometry)
        self.placement_area = area
        self._floor_source = source
        self.floor_plan.area = area.payload()

    def _position_error(self, position):
        if not self.keep_in_room.value:
            return None
        return self.placement_area.position_error(position)

    def _replace_radar(self, radar, *, remember=True):
        current = self.project.radar
        if radar.position_m != current.position_m:
            error = self._position_error(radar.position_m)
            if error:
                raise ValueError(error)
        if remember and (
            radar.position_m != current.position_m
            or radar.orientation_deg != current.orientation_deg
        ):
            self._radar_undo = (self._radar_undo + [current])[-50:]
        self.project = self.project.with_radar(radar)

    @staticmethod
    def _plan_pose(radar):
        return {
            "position_m": list(radar.position_m),
            "orientation_deg": list(radar.orientation_deg),
        }

    def _sync_placement(self):
        if self.placement_area is None:
            return
        if self._placement_draft is not None and self._draft_origin_key != self.radar_pose_key():
            self._placement_draft = None
            self._plan_phase = "pick"
        draft = self._placement_draft
        pose = draft or self.project.radar
        error = self._position_error(pose.position_m)
        busy = not self.canvas.editable
        self.floor_plan.param.update(
            radar={**self._plan_pose(self.project.radar), "key": self.radar_pose_key()},
            draft=self._plan_pose(draft) if draft else {},
            valid=not bool(error),
            phase=self._plan_phase,
            snap=self.snap_grid.value,
            editable=not busy,
        )
        self._syncing_placement = True
        try:
            height = round(pose.position_m[2] - self.placement_area.floor_z, 6)
            self.radar_height.param.update(
                start=min(0.025, height),
                end=max(
                    self.placement_area.ceiling_z - self.placement_area.floor_z - 0.025,
                    height,
                    0.1,
                ),
                value=height,
            )
        finally:
            self._syncing_placement = False
        self.confirm_radar.disabled = busy or draft is None or bool(error)
        self.cancel_radar.disabled = busy or draft is None
        self.undo_radar.disabled = busy or not self._radar_undo
        self.download.disabled = busy or draft is not None
        if draft and error:
            message = "**Cannot place:** " + error
        elif draft:
            message = (
                "Click where it should face, or press Enter to keep its direction."
                if self._plan_phase == "aim"
                else "Preview ready. Press **Place** or Enter."
            )
            message += f" Height {height:g} m · Facing {draft.orientation_deg[0]:.0f}°."
        else:
            message = "Click a location, then a direction. Enter confirms; Escape cancels."
            if error:
                message += " **" + error + "**"
        self.placement_hint.object = message
        limits = self.placement_area.payload()
        self.canvas.placement_limits = {
            key: limits[key] for key in ("triangles", "floor_z", "ceiling_z", "clearance")
        } | {"enabled": self.keep_in_room.value}
        self._update_proposal_traces()
        self.update_apply_state()

    def _update_proposal_traces(self):
        if not getattr(self, "_proposal_traces", None) or self.preview.object is None:
            return
        draft = self._placement_draft
        if draft is None:
            self.preview.object.plotly_restyle({"visible": [False]}, self._proposal_traces)
            return
        p = np.asarray(draft.position_m)
        yaw, pitch = np.deg2rad(draft.orientation_deg[:2])
        end = p + 0.5 * np.asarray(
            [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        )
        color = "#ef4444" if self._position_error(p) else "#fbbf24"
        self.preview.object.plotly_restyle(
            {
                "x": [[p[0]], [p[0], end[0]]],
                "y": [[p[1]], [p[1], end[1]]],
                "z": [[p[2]], [p[2], end[2]]],
                "visible": [True],
                "marker.color": [color],
                "line.color": [color],
            },
            self._proposal_traces,
        )

    def _set_proposal(self, radar, phase="ready"):
        self._placement_draft = radar
        self._draft_origin_key = self.radar_pose_key()
        self._plan_phase = phase
        self._sync_placement()

    def on_plan_gesture(self, event):
        try:
            self._handle_plan_gesture(event)
        finally:
            sequence = event.new.get("sequence") if isinstance(event.new, dict) else None
            if type(sequence) is int:
                self.floor_plan.event_ack = max(sequence, self.floor_plan.event_ack)

    def _handle_plan_gesture(self, event):
        payload = event.new
        if not self.canvas.editable or not isinstance(payload, dict):
            return
        if payload.get("pose_key", self.radar_pose_key()) != self.radar_pose_key():
            return
        kind = payload.get("kind")
        if kind == "confirm" and payload.get("pending_nudge_xy") is not None:
            xy = np.asarray(payload["pending_nudge_xy"], dtype=float)
            if xy.shape != (2,) or not np.all(np.isfinite(xy)):
                return
            radar = self._placement_draft or self.project.radar
            self._set_proposal(replace(radar, position_m=(*xy, radar.position_m[2])))
        if kind in {"confirm", "cancel", "undo"}:
            {
                "confirm": self.confirm_placement,
                "cancel": self.cancel_placement,
                "undo": self.undo_placement,
            }[kind]()
            return
        try:
            if kind == "point":
                point = np.asarray(payload.get("point"), dtype=float)
                if point.shape != (2,) or not np.all(np.isfinite(point)):
                    raise ValueError("Choose a finite point on the floor plan")
                radar = self._placement_draft or self.project.radar
                if self._plan_phase == "aim" and self._placement_draft:
                    direction = point - radar.position_m[:2]
                    if np.linalg.norm(direction) < 0.01:
                        raise ValueError("Choose a direction away from the radar")
                    orientation = (
                        math.degrees(math.atan2(direction[1], direction[0])),
                        *radar.orientation_deg[1:],
                    )
                    self._set_proposal(replace(radar, orientation_deg=orientation))
                else:
                    if self.snap_grid.value:
                        point = np.round(point / 0.05) * 0.05
                    position = (*point, radar.position_m[2])
                    phase = "pick" if self._position_error(position) else "aim"
                    self._set_proposal(replace(radar, position_m=position), phase)
            elif kind == "nudge":
                direction = np.asarray(payload.get("direction"), dtype=float)
                step = float(payload.get("step_m", 0.05))
                if (
                    direction.shape != (2,)
                    or not np.all(np.isfinite(direction))
                    or step not in (0.01, 0.05)
                ):
                    raise ValueError("Use the arrow keys to nudge the radar")
                if not np.isclose(np.linalg.norm(direction), 1.0):
                    raise ValueError("Choose one nudge direction")
                radar = self._placement_draft or self.project.radar
                if "position_xy" in payload:
                    xy = np.asarray(payload["position_xy"], dtype=float)
                    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
                        raise ValueError("Choose a finite point on the floor plan")
                    position = (*xy, radar.position_m[2])
                else:
                    position = np.asarray(radar.position_m) + [*(direction * step), 0.0]
                self._set_proposal(replace(radar, position_m=tuple(position)))
        except (ValueError, TypeError) as exc:
            self.placement_hint.object = "**Cannot place:** " + str(exc)

    def on_height_change(self, event):
        if self._syncing_placement or not self.canvas.editable:
            return
        if event.new is None or not np.isfinite(event.new):
            return
        radar = self._placement_draft or self.project.radar
        position = (*radar.position_m[:2], self.placement_area.floor_z + event.new)
        phase = self._plan_phase if self._placement_draft else "ready"
        self._set_proposal(replace(radar, position_m=position), phase)

    def on_placement_options(self, event):
        if not self._syncing_placement:
            if event.obj is self.snap_grid and event.new and self._placement_draft:
                radar = self._placement_draft
                xy = np.round(np.asarray(radar.position_m[:2]) / 0.05) * 0.05
                self._placement_draft = replace(radar, position_m=(*xy, radar.position_m[2]))
            self._sync_placement()
            self.persist()

    def confirm_placement(self, _event=None):
        if not self.canvas.editable or self._placement_draft is None:
            return
        try:
            draft = self._placement_draft
            radar = replace(
                self.project.radar,
                position_m=draft.position_m,
                orientation_deg=draft.orientation_deg,
            )
            self._replace_radar(radar)
            self._placement_draft = None
            self._plan_phase = "pick"
            self.select_radar(None)
            self.changed()
        except ValueError as exc:
            self.placement_hint.object = "**Cannot place:** " + str(exc)

    def cancel_placement(self, _event=None):
        self._placement_draft = None
        self._plan_phase = "pick"
        self._sync_placement()

    def undo_placement(self, _event=None):
        if not self.canvas.editable:
            return
        self.cancel_placement()
        if self._radar_undo:
            old = self._radar_undo[-1]
            try:
                self._replace_radar(
                    replace(
                        self.project.radar,
                        position_m=old.position_m,
                        orientation_deg=old.orientation_deg,
                    ),
                    remember=False,
                )
            except ValueError as exc:
                self.placement_hint.object = str(exc)
                return
            self._radar_undo.pop()
            self.select_radar(None)
            self.changed()
