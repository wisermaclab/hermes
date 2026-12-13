# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Blender XML/PLY resolution, ZIP lifetime, preview and portable publication."""

import asyncio
import copy
from dataclasses import asdict
from functools import wraps
import gc
from importlib import resources
from io import BytesIO
import json
import pickle
import shutil
import struct
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from bundle_prepare.cli import prepare_from_config
from bundle_prepare.integrity import check_bundle_integrity
from mmWaveRadar.experiments import (
    load_scene_xml,
    load_amass_motion,
    run_human_room_experiment,
)
from mmWaveRadar.scene_io import scene_preview_meshes
from mmWaveRadar import scene_io
from mmWaveRadar.gui.app import (
    _bundle_scene_figure,
    _human_room_export,
    _human_room_scene_figure,
    _scene_xml_boxes,
)
from mmWaveRadar.gui.workflows.human_room import HumanRoomWorkflow
from mmWaveRadar.measurements import load_bundle
from mmWaveRadar.scene_editing import RadarPlacement, SceneProject


@pytest.mark.parametrize(
    "xml,radars",
    [
        (b"<scene>", None),
        (
            b'<scene><shape type="ply"><string name="filename" value="missing.ply"/></shape></scene>',
            None,
        ),
        (b'<scene version="3.0.0"/>', '{"schema_version": 1, "radars": []}'),
    ],
)
def test_failed_zip_validation_immediately_releases_extracted_assets(
    monkeypatch, tmp_path, xml, radars
):
    original = scene_io.TemporaryDirectory
    owners = []

    def temporary(**kwargs):
        owner = original(dir=tmp_path, **kwargs)
        owners.append(owner)
        return owner

    monkeypatch.setattr(scene_io, "TemporaryDirectory", temporary)
    data = BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("scene.xml", xml)
        archive.writestr("unused.bin", b"unused asset")
        if radars is not None:
            archive.writestr("radars.json", radars)
    load = load_scene_xml if radars is None else SceneProject.load
    with pytest.raises((ValueError, OSError)) as retained_error:
        load(data.getvalue(), filename="broken.zip")
    # Holding the traceback must not retain extracted files until garbage collection.
    assert retained_error.value
    assert owners
    assert not list(tmp_path.iterdir())


def ply_bytes(format="ascii"):
    header = f"ply\nformat {format} 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".encode()
    if format == "ascii":
        return header + b"0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
    endian = "<" if format == "binary_little_endian" else ">"
    return (
        header
        + b"".join(
            struct.pack(endian + "3f", *vertex) for vertex in [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        )
        + struct.pack(endian + "B3i", 3, 0, 1, 2)
    )


def test_scene_zip_runtime_path_expansion_keeps_preview_boxes():
    opening = b'<scene version="3.0.0">'
    rest = (
        b'<shape type="cube" id="room_floor"/>'
        b'<shape type="ply" id="chair"><string name="filename" value="chair.ply"/></shape>'
        b"</scene>"
    )
    limit = 2 * 1024**2
    original = opening + b" " * (limit - 1 - len(opening) - len(rest)) + rest
    data = BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("scene.xml", original)
        archive.writestr("chair.ply", ply_bytes())
    scene, _ = scene_io.load_scene_xml(data.getvalue(), filename="room.zip", max_xml_bytes=limit)
    assert len(scene) > limit
    assert [box["id"] for box in _scene_xml_boxes(scene)] == ["room_floor"]


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "blender"
    (root / "meshes").mkdir(parents=True)
    (root / "meshes" / "floor.ply").write_bytes(ply_bytes())
    xml = b"""<scene version="3.0.0">
      <bsdf type="itu-radio-material" id="mat-concrete"><string name="type" value="concrete"/></bsdf>
      <shape type="ply" id="floor">
        <string name="filename" value="meshes/floor.ply"/>
        <transform name="to_world"><scale value="2"/><rotate z="1" angle="90"/><translate x="3" y="4" z="-1"/></transform>
        <ref name="bsdf" id="mat-concrete"/>
      </shape>
    </scene>"""
    (root / "room.xml").write_bytes(xml)
    return root / "room.xml"


def scene_zip(scene, radar=None):
    out = BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("export/scene.xml", scene.read_bytes())
        archive.writestr(
            "export/meshes/floor.ply", (scene.parent / "meshes/floor.ply").read_bytes()
        )
        if radar is not None:
            archive.writestr(
                "export/radars.json", json.dumps({"schema_version": 1, "radars": [asdict(radar)]})
            )
    return out.getvalue()


def test_path_resolution_does_not_depend_on_cwd_or_modify_source(scene, tmp_path, monkeypatch):
    before = scene.read_bytes()
    monkeypatch.chdir(tmp_path)
    runtime, name = load_scene_xml(scene)
    assert name == "room.xml"
    assert ET.fromstring(runtime).find('.//string[@name="filename"]').get("value") == str(
        scene.parent / "meshes/floor.ply"
    )
    assert scene.read_bytes() == before
    assert runtime.portable_xml == before
    assert load_scene_xml(runtime)[0] is runtime
    from sionna.rt import load_scene_from_string

    assert "floor" in load_scene_from_string(runtime.decode(), merge_shapes=False).objects


@pytest.mark.parametrize("aliased_scene_path", [False, True])
def test_absolute_mesh_path_through_symlinked_source_folder(scene, tmp_path, aliased_scene_path):
    alias = tmp_path / "scene-alias"
    alias.symlink_to(scene.parent, target_is_directory=True)
    mesh = alias / "meshes/floor.ply"
    payload = scene.read_bytes().replace(b"meshes/floor.ply", str(mesh).encode())
    scene.write_bytes(payload)
    source = alias / scene.name if aliased_scene_path else scene

    runtime, _ = load_scene_xml(source)

    filename = ET.fromstring(runtime).find('.//string[@name="filename"]').get("value")
    assert filename == str(mesh.resolve())
    assert scene.read_bytes() == runtime.portable_xml == payload


def test_absolute_mesh_path_through_symlink_cannot_be_exported(scene, tmp_path):
    outside = tmp_path / "outside.ply"
    outside.write_bytes(ply_bytes())
    alias = scene.parent / "external.ply"
    alias.symlink_to(outside)
    scene.write_bytes(scene.read_bytes().replace(b"meshes/floor.ply", str(alias).encode()))

    runtime, _ = load_scene_xml(scene)
    assert str(outside).encode() in runtime
    with pytest.raises(scene_io.SceneExportError, match="within the source directory"):
        scene_io.validate_scene_export(runtime)


@pytest.mark.parametrize("kind", ["file", "zip", "absolute_upload"])
def test_missing_mesh_error_names_scene_asset(scene, kind):
    mesh = scene.parent / "meshes/floor.ply"
    mesh.unlink()
    source = scene
    filename = "room.xml"
    if kind == "zip":
        archive = BytesIO()
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr("scene.xml", scene.read_bytes())
        source = archive.getvalue()
        filename = "room.zip"
    elif kind == "absolute_upload":
        source = scene.read_bytes().replace(b"meshes/floor.ply", str(mesh).encode())

    with pytest.raises(
        FileNotFoundError, match="Referenced scene asset was not found: .*floor.ply"
    ):
        load_scene_xml(source, filename=filename)


@pytest.mark.parametrize("absolute", [False, True])
def test_filesystem_scene_with_external_asset_can_simulate_but_cannot_export(
    scene, tmp_path, absolute
):
    shared = tmp_path / "shared"
    shared.mkdir()
    floor = shared / "floor.ply"
    floor.write_bytes(ply_bytes())
    reference = str(floor) if absolute else "../shared/floor.ply"
    scene.write_bytes(scene.read_bytes().replace(b"meshes/floor.ply", reference.encode()))
    runtime, _ = load_scene_xml(scene)
    assert str(floor).encode() in runtime
    with pytest.raises(scene_io.SceneExportError, match="(relative|directory|outside)"):
        scene_io.validate_scene_export(runtime)


def test_corrupt_scene_zip_reports_value_error():
    with pytest.raises(ValueError, match="[Zz][Ii][Pp]"):
        load_scene_xml(b"not a ZIP", filename="broken.zip")


@pytest.mark.parametrize("attribute", [b"", b' value=""'])
def test_scene_rejects_empty_filename_as_input_error(scene, attribute):
    scene.write_bytes(scene.read_bytes().replace(b' value="meshes/floor.ply"', attribute))
    with pytest.raises(ValueError, match="non-empty"):
        load_scene_xml(scene)


def test_corrupt_zip_cli_reports_error_before_simulation(tmp_path, monkeypatch, capsys):
    from mmWaveRadar.gui import scene_cli

    source = tmp_path / "broken.zip"
    source.write_bytes(b"not a ZIP")
    output = tmp_path / "result.zip"
    monkeypatch.setattr(
        scene_cli,
        "load_amass_motion",
        lambda *_args, **_kwargs: SimpleNamespace(sequence=SimpleNamespace(times=[0, 10])),
    )

    @wraps(scene_cli.run_human_room_experiment)
    def unexpected_simulation(**_kwargs):
        pytest.fail("Invalid scene must fail before simulation")

    monkeypatch.setattr(scene_cli, "run_human_room_experiment", unexpected_simulation)
    with pytest.raises(SystemExit) as raised:
        scene_cli.main(
            ["--scene", str(source), "--motion", "unused.npz", "--output", str(output), "--quiet"]
        )
    assert raised.value.code == 2
    error = capsys.readouterr().err
    assert "Invalid scene ZIP" in error and "Traceback" not in error
    assert not output.exists()


@pytest.mark.parametrize("operation", [copy.copy, copy.deepcopy, pickle.dumps])
def test_scene_supports_copy_and_pickle(scene, operation):
    imported, _ = load_scene_xml(scene_zip(scene), filename="room.zip")
    duplicate = operation(imported)
    if operation is pickle.dumps:
        duplicate = pickle.loads(duplicate)
    assert duplicate.source_path.is_file()
    assert len(scene_preview_meshes(duplicate)) == 1


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickled_scene_owns_resources_after_original_cleanup(scene, protocol):
    radar = RadarPlacement(position_m=(1.0, 2.0, 0.35), orientation_deg=(12.0, 0.0, 0.0))
    imported, _ = load_scene_xml(scene_zip(scene, radar), filename="room.zip")
    serialized = pickle.dumps(imported, protocol=protocol)
    imported.owner.cleanup()
    restored = pickle.loads(serialized)
    assert restored.source_name == "room.zip"
    assert restored.source_path.is_file()
    assert len(scene_preview_meshes(restored)) == 1
    assert b"meshes/floor.ply" in restored.portable_xml
    assert scene_io.scene_radar_placement(restored) == radar


def test_scene_copies_keep_resource_owner_and_deepcopy_preview_arrays(scene):
    imported, _ = load_scene_xml(scene_zip(scene), filename="room.zip")
    scene_preview_meshes(imported)
    shallow, deep = copy.copy(imported), copy.deepcopy(imported)
    assert shallow == imported and deep == imported
    assert shallow.owner is imported.owner and deep.owner is imported.owner
    deep.preview_meshes[0]["vertices"][0, 0] += 100
    assert deep.preview_meshes[0]["vertices"][0, 0] != imported.preview_meshes[0]["vertices"][0, 0]
    del imported
    gc.collect()
    assert shallow.source_path.is_file() and deep.source_path.is_file()


def test_sync_scene_bounds_do_not_import_pending_upload(monkeypatch):
    from mmWaveRadar.gui import app

    context = SimpleNamespace(
        remote_access=False,
        human_room_scene_upload=SimpleNamespace(value=b"ZIP", filename="room.zip"),
    )
    workflow = HumanRoomWorkflow(context)
    context.current_human_room_scene = workflow.current_human_room_scene
    monkeypatch.setattr(
        app, "_load_scene_upload", lambda *_: pytest.fail("Synchronous scene import")
    )
    with pytest.raises(scene_io.SceneLoadingError):
        workflow.current_room_boxes_override()


@pytest.mark.parametrize(
    "library,comment,material,error",
    [
        ("../outside.mtl", b"", None, "safe bundle-relative path"),
        ("floor.mtl", b"", None, "scene asset was not found"),
        ("floor.mtl", b"", r"map_Kd C:\textures\wood.png", "Remote scene assets"),
        ("floor.mtl", b"# non-UTF-8: \xff\n", "newmtl wood", "utf-8"),
    ],
)
def test_obj_material_portability_is_checked_on_export(library, comment, material, error):
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr(
            "room/scene.xml",
            '<scene version="3.0.0"><shape type="obj">'
            '<string name="filename" value="floor.obj"/></shape></scene>',
        )
        out.writestr(
            "room/floor.obj",
            f"mtllib {library}\n".encode() + comment + b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        )
        if material is not None:
            out.writestr("room/floor.mtl", material)

    imported, _ = load_scene_xml(archive.getvalue(), filename="room.zip")
    assert scene_preview_meshes(imported)[0]["faces"].shape == (1, 3)
    with pytest.raises(scene_io.SceneExportError, match=error):
        scene_io.validate_scene_export(imported)


@pytest.mark.parametrize("inline", [False, True])
def test_pickled_scene_embeds_external_meshes(scene, tmp_path, inline):
    mesh = scene.parent / "meshes/floor.ply"
    outside = tmp_path / "external.ply"
    mesh.rename(outside)
    reference = str(outside) if inline else "../external.ply"
    scene.write_bytes(scene.read_bytes().replace(b"meshes/floor.ply", reference.encode()))
    imported, _ = load_scene_xml(scene.read_bytes() if inline else scene)
    serialized = pickle.dumps(imported)
    outside.unlink()
    restored = pickle.loads(serialized)
    assert len(scene_preview_meshes(restored)) == 1
    assert str(outside).encode() not in restored


def test_zip_asset_case_is_checked_by_both_preflight_and_import(scene, tmp_path):
    path = tmp_path / "case.zip"
    with zipfile.ZipFile(path, "w") as out:
        out.writestr("scene.xml", scene.read_bytes())
        out.writestr("meshes/Floor.ply", ply_bytes())
    for check in (scene_io.scene_zip_radar_placement, load_scene_xml):
        with pytest.raises(FileNotFoundError, match="meshes/floor.ply"):
            check(path)


@pytest.mark.parametrize("other_mesh", [False, True])
def test_obj_preview_checks_total_geometry_limits_before_mitsuba_loading(
    tmp_path, monkeypatch, other_mesh
):
    import mitsuba as mi

    if mi.variant() is None:
        from sionna.rt import load_scene_from_string

        load_scene_from_string('<scene version="3.0.0"/>')
    path = tmp_path / "room.xml"
    shapes = [
        '<shape type="obj"><string name="filename" value="floor.obj"/></shape>',
    ]
    if other_mesh:
        (tmp_path / "first.ply").write_bytes(ply_bytes())
        shapes.insert(0, '<shape type="ply"><string name="filename" value="first.ply"/></shape>')
    path.write_text("<scene>" + "".join(shapes) + "</scene>")
    (tmp_path / "floor.obj").write_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n")
    imported, _ = load_scene_xml(path)
    total_limit = 6 if other_mesh else 3
    monkeypatch.setattr(scene_io, "_MAX_PREVIEW_VERTICES", total_limit)
    load = mi.load_string

    def load_earlier_mesh(xml):
        assert "floor.obj" not in xml, "Native parsing of the oversized mesh started"
        return load(xml)

    monkeypatch.setattr(mi, "load_string", load_earlier_mesh)
    with pytest.raises(ValueError, match=f"Scene preview exceeds the {total_limit}-vertex limit"):
        scene_preview_meshes(imported)


def test_cube_preview_supports_the_editable_xml_size():
    # Keep a large valid text node so serialization cannot discard the padding.
    padding = b" " * (2 * 1024**2)
    payload = (
        b'<scene><shape type="cube" id="floor"/><string name="padding" value="'
        + padding
        + b'"/></scene>'
    )
    assert _scene_xml_boxes(payload)[0]["id"] == "floor"


@pytest.mark.parametrize("format", ["ascii", "binary_little_endian", "binary_big_endian"])
def test_preview_matches_transformed_mesh_for_ascii_and_binary_ply(scene, format):
    (scene.parent / "meshes/floor.ply").write_bytes(ply_bytes(format))
    runtime, _ = load_scene_xml(scene)
    geometry = scene_preview_meshes(runtime)
    assert len(geometry) == 1
    np.testing.assert_allclose(
        geometry[0]["vertices"], [[3, 4, -1], [3, 6, -1], [1, 4, -1]], atol=1e-6
    )
    np.testing.assert_array_equal(geometry[0]["faces"], [[0, 1, 2]])
    assert scene_preview_meshes(runtime) is geometry
    import plotly.graph_objects as go

    figure = _human_room_scene_figure(
        None, go, frame_index=0, room_boxes_override=geometry, plot_template="plotly_dark"
    )
    trace = next(t for t in figure.data if t.name == "Floor")
    np.testing.assert_allclose(
        np.column_stack((trace.x, trace.y, trace.z)), geometry[0]["vertices"]
    )


def test_gui_zip_cache_keeps_assets_alive_for_preview_and_export(scene):
    scene.write_bytes(scene.read_bytes().replace(b"meshes/floor.ply", b"./meshes/floor.ply"))
    context = SimpleNamespace(
        remote_access=False,
        human_room_scene_upload=SimpleNamespace(value=scene_zip(scene), filename="room.zip"),
    )
    workflow = HumanRoomWorkflow(context)
    imported, name = asyncio.run(workflow.prepare_scene_inputs())
    assert name == "room.zip" and imported.source_path.is_file()
    assert workflow.current_human_room_scene()[0] is imported
    assert len(scene_preview_meshes(imported)) == 1
    context.human_room_scene_upload.value = None
    assert workflow.current_human_room_scene() == (None, None)
    gc.collect()
    assert imported.source_path.is_file()  # An in-flight job/result still owns it.
    assert len(scene_preview_meshes(imported)) == 1


@pytest.mark.parametrize(
    "reference", ["../outside.ply", "/etc/passwd", "https://example.com/floor.ply"]
)
def test_zip_cannot_reference_files_outside_its_assets(scene, reference):
    content = scene.read_bytes().replace(b"meshes/floor.ply", reference.encode())
    payload = BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("scene.xml", content)
    with pytest.raises(ValueError):
        load_scene_xml(payload.getvalue(), filename="room.zip")


def test_zip_rejects_ambiguous_xml_missing_assets_and_traversal(scene):
    for files in [
        {"a.xml": b"<scene/>", "b.xml": b"<scene/>"},
        {"scene.xml": scene.read_bytes()},
        {"../scene.xml": b"<scene/>"},
    ]:
        payload = BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        with pytest.raises((ValueError, FileNotFoundError)):
            load_scene_xml(payload.getvalue(), filename="room.zip")


@pytest.mark.parametrize("zip_output", [False, True])
def test_prepared_bundle_copies_folder_and_replays_after_source_removal(
    scene, tmp_path, zip_output
):
    scene.write_bytes(scene.read_bytes().replace(b"meshes/floor.ply", b"./meshes/floor.ply"))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for item in resources.files("bundle_prepare").joinpath("data/static_target").iterdir():
        if item.is_file():
            (inputs / item.name).write_bytes(item.read_bytes())
    config = json.loads((inputs / "prepare.json").read_text())
    config["scene"] = str(scene)
    (inputs / "prepare.json").write_text(json.dumps(config))
    output = tmp_path / ("bundle.zip" if zip_output else "bundle")
    prepare_from_config(inputs / "prepare.json", output=output)
    shutil.rmtree(scene.parent)
    relocated = tmp_path / ("relocated.zip" if zip_output else "relocated")
    output.rename(relocated)
    loaded = load_bundle(relocated)
    assert loaded.bundle.descriptor["scene"] == {
        "file": "scene/scene.xml",
        "assets": ["scene/meshes/floor.ply"],
    }
    assert check_bundle_integrity(relocated)["valid"]
    assert (
        ET.parse(loaded.bundle.scene_path).find('.//string[@name="filename"]').get("value")
        == "meshes/floor.ply"
    )
    from sionna.rt import load_scene

    assert "floor" in load_scene(str(loaded.bundle.scene_path), merge_shapes=False).objects
    import plotly.graph_objects as go

    figure = _bundle_scene_figure(loaded, go, plot_template="plotly_dark")
    assert any(t.name == "Floor" for t in figure.data)


def test_bundle_preview_does_not_duplicate_a_legacy_baked_target(scene, tmp_path):
    inputs = tmp_path / "static-inputs"
    inputs.mkdir()
    for item in resources.files("bundle_prepare").joinpath("data/static_target").iterdir():
        if item.is_file():
            (inputs / item.name).write_bytes(item.read_bytes())
    output = tmp_path / "static-bundle"
    prepare_from_config(inputs / "prepare.json", output=output)
    descriptor = json.loads((output / "bundle.json").read_text())
    with np.load(output / descriptor["target"]["mesh"]) as archive:
        vertices, faces = archive["vertices"], archive["faces"]
    obj = "".join(f"v {x} {y} {z}\n" for x, y, z in vertices) + "".join(
        "f " + " ".join(str(int(i) + 1) for i in face) + "\n" for face in faces
    )
    (output / "scene/baked.obj").write_text(obj)
    descriptor["target"]["obj"] = "scene/baked.obj"
    descriptor["scene"]["assets"].append("scene/baked.obj")
    (output / "bundle.json").write_text(json.dumps(descriptor))
    tree = ET.parse(output / descriptor["scene"]["file"])
    shape = ET.SubElement(tree.getroot(), "shape", type="obj", id="baked_target")
    ET.SubElement(shape, "string", name="filename", value="baked.obj")
    tree.write(output / descriptor["scene"]["file"])
    import plotly.graph_objects as go

    figure = _bundle_scene_figure(load_bundle(output), go, plot_template="plotly_dark")
    assert any(trace.name == "Bundle target" for trace in figure.data)
    assert not any(trace.name == "Baked Target" for trace in figure.data)


def test_dynamic_export_copies_zip_meshes_after_a_real_po_run(scene, tmp_path):
    tetra = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.4]], np.float32)
    motion = tmp_path / "motion.npz"
    np.savez(
        motion,
        vertices=np.stack([tetra, tetra]),
        faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        times=[0, 0.1],
    )
    source, name = load_scene_xml(scene_zip(scene), filename="blender.zip")
    result = run_human_room_experiment(
        human_motion=load_amass_motion(motion),
        scene_xml=source,
        scene_xml_filename=name,
        human_position_m=(2, 0, 0),
        num_frames=1,
        num_chirps_per_frame=2,
        num_adc_samples=8,
        selected_tx_indices=(0,),
        selected_rx_indices=(0,),
        compute_backend="numpy",
        solver="po",
    )
    output = tmp_path / "dynamic.zip"
    output.write_bytes(_human_room_export(result).getvalue())
    source.owner.cleanup()  # Replay must depend exclusively on the exported files.
    loaded = load_bundle(output)
    assert loaded.bundle.scene_path.name == "scene.xml"
    assert loaded.bundle.descriptor["schema_version"] == 3
    assert "environment" not in loaded.bundle.descriptor
    assert loaded.bundle.descriptor["scene"]["metadata"]["scene_editable"] is False
    assert "coordinate_system" in loaded.bundle.descriptor["scene"]["metadata"]
    assert (loaded.root / "scene/meshes/floor.ply").is_file()
    assert "floor.ply" in loaded.bundle.scene_path.read_text()
    assert str(scene.parent) not in loaded.bundle.scene_path.read_text()
    assert check_bundle_integrity(output)["valid"]


@pytest.mark.parametrize("zipped", [False, True])
def test_scene_cli_imports_mesh_assets_from_another_cwd(scene, tmp_path, monkeypatch, zipped):
    from mmWaveRadar.gui.scene_cli import main

    tetra = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.4]], np.float32)
    motion = tmp_path / "cli-motion.npz"
    np.savez(
        motion,
        vertices=np.stack([tetra, tetra]),
        faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        times=[0, 0.1],
    )
    source = scene
    if zipped:
        source = tmp_path / "blender.zip"
        source.write_bytes(scene_zip(scene))
    output = tmp_path / "cli-bundle.zip"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert (
        main(
            [
                "--scene",
                str(source),
                "--motion",
                str(motion),
                "--solvers",
                "po",
                "--backend",
                "numpy",
                "--num-frames",
                "1",
                "--chirps",
                "2",
                "--adc-samples",
                "8",
                "--tx-indices",
                "0",
                "--rx-indices",
                "0",
                "--output",
                str(output),
                "--quiet",
            ]
        )
        == 0
    )
    shutil.rmtree(scene.parent)
    loaded = load_bundle(output)
    assert (loaded.root / "scene/meshes/floor.ply").is_file()
    assert check_bundle_integrity(output)["valid"]
