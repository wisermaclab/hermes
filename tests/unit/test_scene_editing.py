# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Scene edits remain portable and placed radars use the scene world frame."""

from io import BytesIO
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from mmWaveRadar.gui.app import _scene_xml_boxes
from mmWaveRadar.scene_editing import RadarPlacement, SceneProject
from mmWaveRadar.scene_io import scene_preview_meshes
from mmWaveRadar.experiments import run_human_room_experiment
from mmWaveRadar.targets import MeshSequence


def mesh_zip(namespace=False, *, before_mesh=b""):
    output = BytesIO()
    xml = (
        b"""<scene version="3.0.0">
      <bsdf type="diffuse" id="visual"><rgb name="reflectance" value="0.5,0.5,0.5"/></bsdf>
      """
        + before_mesh
        + b"""
      <shape type="ply" id="floor"><string name="filename" value="meshes/floor.ply"/>
        <transform name="to_world"><translate x="2" y="3" z="-1"/></transform>
        <ref name="bsdf" id="visual"/></shape></scene>"""
    )
    ply = b"""ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
0 1 0
3 0 1 2
"""
    if namespace:
        xml = xml.replace(b"<scene ", b'<scene xmlns="urn:hermes:scene" ', 1)
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("blender/room.xml", xml)
        archive.writestr("blender/meshes/floor.ply", ply)
    return output.getvalue(), ply


@pytest.mark.parametrize("namespace", [False, True])
def test_material_edit_preserves_assets_and_radar_placements_after_zip_round_trip(namespace):
    from sionna.rt import load_scene_from_string

    raw, ply = mesh_zip(namespace=namespace)
    original = SceneProject.load(raw, filename="blender.zip")
    project = original.with_material(0, "concrete", 0.25).with_radar(
        RadarPlacement("Radar", (1, 2, 3), (40, -10, 20), board_model="AWRL6844EVM")
    )
    assert original.objects[0]["material"] is None
    scene = load_scene_from_string(project.scene_xml.decode(), merge_shapes=False)
    scene.frequency = 60e9
    material = scene.objects["floor"].radio_material
    assert float(np.asarray(material.relative_permittivity)[0]) == pytest.approx(5.24)
    assert float(np.asarray(material.scattering_coefficient)[0]) == pytest.approx(0.25)
    archive_bytes = project.to_zip().getvalue()
    with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
        assert archive.read("meshes/floor.ply") == ply
        assert b"hermes-scene-" not in archive.read("scene.xml")
        assert (
            ET.fromstring(archive.read("scene.xml"))
            .find(".//{*}string[@name='filename']")
            .get("value")
            == "meshes/floor.ply"
        )
    restored = SceneProject.load(archive_bytes, filename="edited.zip")
    assert restored.radars == project.radars
    assert restored.objects == project.objects
    assert (
        scene_preview_meshes(restored.scene_xml)[0]["object_index"] == restored.objects[0]["index"]
    )
    np.testing.assert_allclose(
        scene_preview_meshes(restored.scene_xml)[0]["vertices"],
        [[2, 3, -1], [3, 3, -1], [2, 4, -1]],
    )


def test_scene_objects_keep_their_indices_across_cube_and_mesh_previews():
    raw, _ = mesh_zip(
        namespace=True,
        before_mesh=b"""
        <shape type="shapegroup" id="group">
          <shape type="cube" id="group_cube"/>
        </shape>
        <shape type="instance" id="copy"><ref id="group"/></shape>
        <shape type="cube"/>
        """,
    )
    project = SceneProject.load(raw, filename="blender.zip")
    boxes = _scene_xml_boxes(project.scene_xml)
    (mesh,) = scene_preview_meshes(project.scene_xml)
    assert [obj["name"] for obj in project.objects] == ["group_cube", "Object 2", "floor"]
    assert [(box["id"], box["object_index"]) for box in boxes] == [
        ("group_cube", 0),
        ("scene_cube_8", 1),
    ]
    assert (mesh["id"], mesh["object_index"]) == ("floor", 2)

    edited = project.with_material(mesh["object_index"], "concrete")
    (edited_mesh,) = scene_preview_meshes(edited.scene_xml)
    assert edited.objects[2]["material"] == "concrete"
    assert edited_mesh["vertices"] is mesh["vertices"]
    assert edited_mesh["material"] == "hermes-editor-material-2"


@pytest.mark.parametrize(
    "position,orientation",
    [((np.nan, 0, 0), (0, 0, 0)), ((0, 0), (0, 0, 0)), ((0, 0, 0), (0, np.inf, 0))],
)
def test_radar_placement_rejects_invalid_pose(position, orientation):
    with pytest.raises(ValueError, match="three finite"):
        RadarPlacement(position_m=position, orientation_deg=orientation)


def test_scene_requires_exactly_one_radar():
    scene = b'<scene version="3.0.0"/>'
    with pytest.raises(ValueError, match="exactly one"):
        SceneProject(scene, ())
    with pytest.raises(ValueError, match="exactly one"):
        SceneProject(scene, (RadarPlacement(), RadarPlacement()))


def test_custom_material_parameters_survive_export_and_reach_the_solver():
    from sionna.rt import load_scene_from_string

    raw, _ = mesh_zip()
    original = SceneProject.load(raw, filename="scene.zip")
    edited = original.with_material(
        0,
        "custom",
        0.3,
        relative_permittivity=4.2,
        conductivity=0.04,
        thickness=0.2,
        xpd_coefficient=0.1,
    )
    restored = SceneProject.load(edited.to_zip().getvalue(), filename="edited.zip")
    assert restored.objects == edited.objects
    assert original.objects[0]["material"] is None
    scene = load_scene_from_string(restored.scene_xml.decode(), merge_shapes=False)
    scene.frequency = 60e9
    material = scene.objects["floor"].radio_material
    for key, expected in {
        "relative_permittivity": 4.2,
        "conductivity": 0.04,
        "thickness": 0.2,
        "scattering_coefficient": 0.3,
        "xpd_coefficient": 0.1,
    }.items():
        assert float(np.asarray(getattr(material, key))[0]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "parameters",
    [
        {"relative_permittivity": 0.5},
        {"relative_permittivity": np.nan},
        {"conductivity": -1.0},
        {"conductivity": np.inf},
        {"thickness": 0.0},
        {"xpd_coefficient": 1.1},
        {"scattering": -0.1},
    ],
)
def test_custom_material_rejects_invalid_physical_parameters(parameters):
    from mmWaveRadar.experiments import prepared_room_boxes
    from mmWaveRadar.tutorial_support import prepared_room_scene_xml_for_boxes

    project = SceneProject.load(prepared_room_scene_xml_for_boxes(prepared_room_boxes()).encode())
    with pytest.raises(ValueError):
        project.with_material(0, "custom", **parameters)


def test_radar_rejects_unknown_hardware_preset():
    with pytest.raises(ValueError, match="hardware preset"):
        RadarPlacement(board_model="unknown")


def test_translating_radar_and_human_together_preserves_adc_and_exported_pose():
    vertices = np.asarray(
        [[2, -0.125, -0.125], [2, -0.125, 0.125], [2, 0.125, -0.125]], dtype=np.float32
    )
    kwargs = dict(
        scene_xml=b'<scene version="3.0.0"/>',
        human_position_m=None,
        solver="po",
        num_frames=1,
        num_adc_samples=16,
        num_chirps_per_frame=2,
        selected_tx_indices=(0,),
        selected_rx_indices=(0,),
        antenna_pattern_mode="none",
        po_integration_mode="face_centroid",
        radar_orientation_deg=(15, -10, 20),
    )
    results = []
    for offset in ((0, 0, 0), (1, 2, 3)):
        motion = MeshSequence(
            vertices=(vertices + offset)[None],
            faces=np.asarray([[0, 1, 2]], dtype=np.uint32),
            times=np.asarray([0.0]),
        )
        results.append(
            run_human_room_experiment(human_motion=motion, radar_position_m=offset, **kwargs)
        )
    assert np.max(np.abs(results[0].adc)) > 0
    np.testing.assert_allclose(results[0].adc, results[1].adc, rtol=2e-5, atol=1e-15)
    np.testing.assert_allclose(results[1].radar_position_m, (1, 2, 3))
    assert results[1].manifest.radar.parameters["position_m"] == [1, 2, 3]
    assert results[1].manifest.scene.parameters["coordinate_frame"] == "world"
