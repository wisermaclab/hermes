# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Floor footprints and room limits for interactive radar placement."""

from dataclasses import dataclass
import re

import numpy as np
from scipy.spatial import ConvexHull, QhullError

_NON_FLOOR_WORDS = ("lamp", "light", "fixture", "ceiling", "wall", "roof")


def _geometry_mesh(item):
    """Return the vertices and triangular faces for a room geometry entry."""
    if "vertices" in item:
        return np.asarray(item["vertices"], dtype=float), np.asarray(item["faces"], dtype=np.int64)
    return _box_mesh(item["translate"], item["scale"])


def _box_mesh(center, half_extent):
    """Return vertices and triangular faces for one axis-aligned room box."""

    center = np.asarray(center, dtype=float)
    half_extent = np.asarray(half_extent, dtype=float)
    signs = np.asarray(
        [
            (-1, -1, -1),
            (1, -1, -1),
            (1, 1, -1),
            (-1, 1, -1),
            (-1, -1, 1),
            (1, -1, 1),
            (1, 1, 1),
            (-1, 1, 1),
        ],
        dtype=float,
    )
    vertices = center[None, :] + signs * half_extent[None, :]
    faces = np.asarray(
        [
            (0, 1, 2),
            (0, 2, 3),
            (4, 6, 5),
            (4, 7, 6),
            (0, 4, 5),
            (0, 5, 1),
            (1, 5, 6),
            (1, 6, 2),
            (2, 6, 7),
            (2, 7, 3),
            (3, 7, 4),
            (3, 4, 0),
        ],
        dtype=np.int64,
    )
    return vertices, faces


def _inside_triangles(point, triangles, tolerance=0.005):
    """Triangle union, allowing millimetre seams between floor boards."""
    if len(triangles) == 0:
        return False
    edges = np.roll(triangles, -1, axis=1) - triangles
    offsets = np.asarray(point) - triangles
    cross = edges[..., 0] * offsets[..., 1] - edges[..., 1] * offsets[..., 0]
    allowance = tolerance * np.linalg.norm(edges, axis=2)
    return bool(np.any(np.all(cross >= -allowance, axis=1) | np.all(cross <= allowance, axis=1)))


@dataclass(frozen=True)
class PlacementArea:
    triangles: np.ndarray
    floor_z: float
    ceiling_z: float
    display_bounds: tuple
    footprints: tuple
    source: str = "Scene floor"
    clearance: float = 0.025

    def contains_xy(self, xy):
        # Check a small disk, not just the marker centre, at floor boundaries.
        return all(
            _inside_triangles(
                np.asarray(xy) + self.clearance * np.asarray([np.cos(a), np.sin(a)]),
                self.triangles,
            )
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)
        )

    def position_error(self, position):
        p = np.asarray(position, dtype=float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            return "Choose a finite radar position."
        if not len(self.triangles):
            return "No floor detected. Turn off Keep inside room to place freely."
        if not self.contains_xy(p[:2]):
            return "Choose a spot inside the room, clear of its edge."
        if not self.floor_z + self.clearance <= p[2] <= self.ceiling_z - self.clearance:
            return "Keep the radar between the floor and ceiling."
        return None

    def payload(self):
        return {
            "triangles": self.triangles.tolist(),
            "floor_z": self.floor_z,
            "ceiling_z": self.ceiling_z,
            "bounds": self.display_bounds,
            "footprints": list(self.footprints),
            "source": self.source,
            "clearance": self.clearance,
        }


def _is_floor_name(name):
    """Recognize floor surface labels while excluding common fixture names."""
    separated = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(name))
    words = set(re.findall(r"[^\W\d_]+", separated.casefold()))
    if "table" in words or any(term in word for word in words for term in _NON_FLOOR_WORDS):
        return False
    return "ground" in words or any("floor" in word for word in words)


def scene_placement_area(geometry):
    """Use the largest named floor surface, excluding radar and furniture extents.

    Unidentified geometry is never silently treated as a valid floor. Its room
    coordinates remain available with the placement limits disabled.
    """
    meshes = [(item, *_geometry_mesh(item)) for item in geometry]
    if not meshes:
        return PlacementArea(np.empty((0, 3, 2)), 0.0, 3.0, ((-1.0, -1.0), (1.0, 1.0)), ())
    lower = np.min([v.min(axis=0) for _, v, _ in meshes], axis=0)
    upper = np.max([v.max(axis=0) for _, v, _ in meshes], axis=0)
    floors, floor_areas, footprints, ceilings, wall_tops = [], [], [], [], []
    for item, vertices, faces in meshes:
        name = str(item["id"]).casefold()
        if _is_floor_name(item["id"]):
            triangles = vertices[faces]
            horizontal = np.ptp(triangles[:, :, 2], axis=1) < 1e-4
            xy = triangles[:, :, :2]
            a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
            area2 = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
            usable = horizontal & (area2 > 1e-7)
            if np.any(usable):
                floors.append(triangles[usable])
                floor_areas.append(area2[usable])
        elif "ceiling" in name:
            ceilings.append(float(vertices[:, 2].min()))
        elif "wall" in name:
            wall_tops.append(float(vertices[:, 2].max()))
        else:
            points = np.unique(vertices[:, :2], axis=0)
            try:
                hull = ConvexHull(points)
            except QhullError:
                continue
            if hull.volume > 0.002:
                footprints.append(
                    {"name": str(item["id"]), "points": points[hull.vertices].tolist()}
                )
    floor_z = float(lower[2])
    footprint = np.empty((0, 3, 2))
    if floors:
        floors = np.concatenate(floors)
        elevations = floors[:, :, 2].max(axis=1)
        order = np.argsort(elevations)
        starts = np.r_[0, np.flatnonzero(np.diff(elevations[order]) >= 1e-4) + 1]
        areas = np.add.reduceat(np.concatenate(floor_areas)[order], starts)
        # Coplanar floor patches combine. When two levels have equal area,
        # prefer the exposed upper surface over its underside or base slab.
        level = np.flatnonzero(np.isclose(areas, areas.max()))[-1]
        end = starts[level + 1] if level + 1 < len(starts) else len(order)
        floor_z = float(elevations[order[end - 1]])
        footprint = floors[order[starts[level] : end], :, :2]
    ceiling_z = min(ceilings) if ceilings else max(wall_tops, default=floor_z + 3.0)
    if ceiling_z <= floor_z + 0.1:
        ceiling_z = floor_z + 3.0
    return PlacementArea(
        footprint,
        floor_z,
        ceiling_z,
        (lower[:2].tolist(), upper[:2].tolist()),
        tuple(footprints),
        "Scene floor" if len(footprint) else "No floor detected",
    )
