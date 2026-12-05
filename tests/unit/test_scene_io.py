# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Blender XML/PLY resolution, ZIP lifetime, preview and portable publication."""

import gc
import copy
import pickle
import asyncio
import threading
from functools import wraps
from importlib import resources
from io import BytesIO
import json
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
from mmWaveRadar.gui.app import _bundle_scene_figure, _human_room_export, _human_room_scene_figure
from mmWaveRadar.gui.workflows.human_room import HumanRoomWorkflow
from mmWaveRadar.measurements import load_bundle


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


def scene_zip(scene):
    out = BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("export/scene.xml", scene.read_bytes())
        archive.writestr(
            "export/meshes/floor.ply", (scene.parent / "meshes/floor.ply").read_bytes()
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


def test_absolute_mesh_path_through_symlink_cannot_escape_source_folder(scene, tmp_path):
    outside = tmp_path / "outside.ply"
    outside.write_bytes(ply_bytes())
    alias = scene.parent / "external.ply"
    alias.symlink_to(outside)
    scene.write_bytes(scene.read_bytes().replace(b"meshes/floor.ply", str(alias).encode()))

    with pytest.raises(ValueError, match="within the source directory"):
        load_scene_xml(scene)


@pytest.mark.parametrize("zipped", [False, True])
def test_missing_mesh_error_names_scene_asset(scene, zipped):
    (scene.parent / "meshes/floor.ply").unlink()
    source = scene
    if zipped:
        archive = BytesIO()
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr("scene.xml", scene.read_bytes())
        source = archive.getvalue()

    with pytest.raises(FileNotFoundError, match="Referenced scene asset was not found"):
        load_scene_xml(source, filename="room.zip" if zipped else "room.xml")


@pytest.mark.parametrize("absolute", [False, True])
def test_filesystem_scene_rejects_external_asset_before_simulation(scene, tmp_path, absolute):
    shared = tmp_path / "shared"
    shared.mkdir()
    floor = shared / "floor.ply"
    floor.write_bytes(ply_bytes())
    reference = str(floor) if absolute else "../shared/floor.ply"
    scene.write_bytes(scene.read_bytes().replace(b"meshes/floor.ply", reference.encode()))
    with pytest.raises(ValueError, match="(relative|directory|outside)"):
        load_scene_xml(scene)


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
    result = scene_cli.main(
        ["--scene", str(source), "--motion", "unused.npz", "--output", str(output), "--quiet"]
    )
    assert result == 1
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
    imported, _ = load_scene_xml(scene_zip(scene), filename="room.zip")
    serialized = pickle.dumps(imported, protocol=protocol)
    imported.owner.cleanup()
    restored = pickle.loads(serialized)
    assert restored.source_name == "room.zip"
    assert restored.source_path.is_file()
    assert len(scene_preview_meshes(restored)) == 1
    assert b"meshes/floor.ply" in restored.portable_xml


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
    context = SimpleNamespace(
        remote_access=False,
        human_room_scene_upload=SimpleNamespace(value=b"ZIP", filename="room.zip"),
    )
    workflow = HumanRoomWorkflow(context)
    monkeypatch.setattr(
        workflow, "_import_scene", lambda *_: pytest.fail("Synchronous scene import")
    )
    assert workflow.current_room_boxes_override() == ()
    workflow.sync_human_position_bounds()


def test_first_gui_scene_import_and_mesh_loading_leave_event_loop_responsive(scene, monkeypatch):
    pn = pytest.importorskip("panel")
    pytest.importorskip("plotly")
    import param
    from mmWaveRadar.gui import app

    monkeypatch.setattr(app, "_default_amass_motion_path", lambda: None)
    application = app.build_app()
    upload = next(
        w
        for w in application.main[0].select(pn.widgets.FileInput)
        if w.label == "Static environment scene (.xml or .zip, optional)"
    )
    callback = next(
        w.fn
        for w in upload.param.watchers["value"]["value"]
        if w.fn.__name__ == "on_human_room_controls"
    )
    with param.parameterized.discard_events(upload):
        upload.filename = "room.zip"
        upload.value = scene_zip(scene)
    main_thread = threading.get_ident()
    started, release = threading.Event(), threading.Event()
    import_threads, mesh_threads = [], []
    real_import, real_geometry = app._load_scene_upload, app._scene_preview_geometry

    def gated_import(*args, **kwargs):
        import_threads.append(threading.get_ident())
        assert threading.get_ident() != main_thread
        started.set()
        assert release.wait(5)
        return real_import(*args, **kwargs)

    def checked_geometry(*args, **kwargs):
        mesh_threads.append(threading.get_ident())
        assert threading.get_ident() != main_thread
        return real_geometry(*args, **kwargs)

    monkeypatch.setattr(app, "_load_scene_upload", gated_import)
    monkeypatch.setattr(app, "_scene_preview_geometry", checked_geometry)

    async def exercise():
        task = asyncio.create_task(callback(None))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            heartbeat = asyncio.Event()
            asyncio.get_running_loop().call_soon(heartbeat.set)
            await asyncio.wait_for(heartbeat.wait(), 0.5)
            assert not task.done()
        finally:
            release.set()
        await asyncio.wait_for(task, 10)
        await callback(None)

    asyncio.run(exercise())
    assert len(import_threads) == len(mesh_threads) == 1
    assert callback.__self__._scene_import is not None


def test_old_scene_import_cannot_overwrite_new_upload(monkeypatch):
    upload = SimpleNamespace(value=b"old", filename="old.zip")
    workflow = HumanRoomWorkflow(
        SimpleNamespace(remote_access=False, human_room_scene_upload=upload)
    )
    started, release = threading.Event(), threading.Event()

    def gated_import(raw, filename):
        if filename == "old.zip":
            started.set()
            assert release.wait(5)
        return raw, ({"id": filename},)

    monkeypatch.setattr(workflow, "_import_scene", gated_import)

    async def exercise():
        old_task = asyncio.create_task(workflow._prepare_scene())
        try:
            assert await asyncio.to_thread(started.wait, 2)
            upload.value, upload.filename = b"new", "new.zip"
            await workflow._prepare_scene()
        finally:
            release.set()
        await asyncio.wait_for(old_task, 5)
        assert workflow.current_human_room_scene() == (b"new", "new.zip")
        assert workflow.current_room_boxes_override() == ({"id": "new.zip"},)

    asyncio.run(exercise())


def test_bundle_scene_preview_failure_does_not_block_data(scene, monkeypatch):
    from mmWaveRadar.gui import app

    def failed_preview(_scene):
        raise ValueError("scene PLY exceeds preview geometry limits")

    monkeypatch.setattr(app, "_scene_preview_geometry", failed_preview)
    assert app._bundle_scene_boxes(scene) == ()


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
    imported, name = workflow.current_human_room_scene()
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
