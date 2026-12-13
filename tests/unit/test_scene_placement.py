# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

import json

import numpy as np
import pytest

from mmWaveRadar.scene_placement import scene_placement_area


def box(name, center, half):
    return {"id": name, "translate": center, "scale": half}


def test_floor_surface_and_ceiling_ignore_furniture_and_lower_slab():
    area = scene_placement_area(
        [
            box("floor_slab", (2, 0, -1.1), (2, 2, 0.05)),
            box("floor_oak", (2, 0, -1.045), (2, 2, 0.01)),
            box("bed", (3, 1, 0.5), (0.9, 1, 0.3)),
            box("Floor_1_Ceiling", (2, 0, 2.05), (2, 2, 0.05)),
        ]
    )
    assert area.floor_z == pytest.approx(-1.035)
    assert area.ceiling_z == pytest.approx(2.0)
    assert area.position_error((1, 0, 0)) is None
    assert area.position_error((-1, 0, 0))
    assert area.position_error((1, 0, -1.04))
    assert area.position_error((1, 0, 2.0))
    assert [s["name"] for s in area.footprints] == ["bed"]
    json.dumps(area.payload())


def test_concave_floor_does_not_allow_the_empty_part_of_its_bounding_box():
    area = scene_placement_area(
        [
            box("floor_a", (0.5, 1, 0), (0.5, 1, 0.02)),
            box("floor_b", (1.5, 0.5, 0), (0.5, 0.5, 0.02)),
        ]
    )
    assert area.contains_xy((0.5, 1.5))
    assert area.contains_xy((1.5, 0.5))
    assert not area.contains_xy((1.5, 1.5))
    assert not area.contains_xy((0.0, 0.5))


def test_floorboard_seams_are_allowed_but_outer_edges_are_not():
    area = scene_placement_area(
        [
            box("floor_plank_a", (0.499, 0, 0), (0.499, 1, 0.02)),
            box("floor_plank_b", (1.501, 0, 0), (0.499, 1, 0.02)),
        ]
    )
    assert area.contains_xy((1.0, 0))
    assert not area.contains_xy((2.0, 0))


def test_unnamed_geometry_explains_how_to_place_without_floor_limits():
    area = scene_placement_area([box("mesh_0", (0, 0, 1), (2, 3, 1))])
    assert not len(area.triangles)
    assert area.position_error((0, 0, 1)) == (
        "No floor detected. Turn off Keep inside room to place freely."
    )
    assert area.payload()["source"] == "No floor detected"
    json.dumps(area.payload())


@pytest.mark.parametrize("position", [(float("nan"), 0, 1), (0, 0, float("inf")), (1, 2)])
def test_nonfinite_or_incomplete_positions_are_rejected(position):
    area = scene_placement_area([box("floor", (0, 0, 0), (2, 2, 0.02))])
    assert area.position_error(position)


@pytest.mark.parametrize(
    "floor_name",
    ["Floor.Oak.001", "floor1", "Floor01", "Floors", "Flooring", "woodfloor", "groundfloor"],
)
def test_floor_detection_ignores_fixtures_and_prefers_the_room_surface(floor_name):
    area = scene_placement_area(
        [
            box(floor_name, (0, 0, -0.05), (3, 2, 0.05)),
            box("floor_lamp", (0, 0, 1), (0.15, 0.15, 1)),
            box("background_wall", (0, 2, 1.5), (3, 0.01, 1.5)),
            box("floor_tile", (0, 0, 0.05), (0.2, 0.2, 0.01)),
        ]
    )
    assert area.floor_z == pytest.approx(0)
    assert area.ceiling_z == pytest.approx(3)
    assert area.position_error((2, 1, 1.0)) is None
    assert [item["name"] for item in area.footprints] == ["floor_lamp"]
    lamps_only = scene_placement_area(
        [box(name, (0, 0, 1), (1, 1, 1)) for name in ("FloorLamp", "Floor1Lamp")]
    )
    assert not len(lamps_only.triangles)
