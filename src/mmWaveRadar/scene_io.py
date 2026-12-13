# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Local XML/asset imports shared by dynamic scenes and their previews."""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Callable
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZIP_STORED, ZipFile
import zlib

import numpy as np

from bundle_prepare.archives import extract_bundle_zip, validated_zip_members, ZipExtractionLimits
from bundle_prepare.paths import portable_relative_path, safe_bundle_file
from bundle_prepare.scene_assets import collect_scene_assets, count_obj_geometry

MAX_SCENE_XML_BYTES = 8 * 1024**2
MAX_SCENE_ZIP_BYTES = 128 * 1024**2
SCENE_ZIP_LIMITS = ZipExtractionLimits(
    max_zip_members=1024,
    max_zip_member_bytes=256 * 1024**2,
    max_zip_total_bytes=512 * 1024**2,
    max_zip_compression_ratio=200.0,
)
_MAX_PREVIEW_VERTICES = 2_000_000
_MAX_PREVIEW_FACES = 4_000_000
_MAX_RADAR_SIDECAR_BYTES = 64 * 1024


class SceneLoadingError(ValueError):
    """The selected scene is awaiting asynchronous preparation."""


class SceneExportError(ValueError):
    """A scene fails the portable bundle rules."""


def _check_cancelled(cancel_check):
    if cancel_check is not None and cancel_check():
        raise InterruptedError("Scene import cancelled")


def _is_scene_document(path):
    return (
        path.suffix.casefold() == ".xml"
        and "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    )


class _SceneXML(bytes):
    """Runtime XML retaining its portable source and any extracted asset owner.

    This remains a bytes value for existing experiment/GUI callers. Keeping the
    source on the value also keeps ZIP assets alive in running jobs and results
    after the upload widget changes or is cleared.
    """

    source_path: Path | None
    portable_xml: bytes
    source_name: str
    owner: TemporaryDirectory | None
    radar_sidecar_path: Path | None
    preview_meshes: tuple[dict, ...] | None

    def __new__(cls, runtime, *, source_path, portable_xml, source_name, owner=None):
        value = super().__new__(cls, runtime)
        value.source_path = source_path
        value.portable_xml = portable_xml
        value.source_name = source_name
        value.owner = owner
        value.radar_sidecar_path = None
        value.preview_meshes = None
        value.geometry_key = object()
        value.radar_placement = None
        value.radar_placement_loaded = False
        return value

    def __copy__(self):
        result = type(self)(
            bytes(self),
            source_path=self.source_path,
            portable_xml=self.portable_xml,
            source_name=self.source_name,
            owner=self.owner,
        )
        result.preview_meshes = self.preview_meshes
        result.radar_sidecar_path = self.radar_sidecar_path
        result.geometry_key = self.geometry_key
        result.radar_placement = self.radar_placement
        result.radar_placement_loaded = self.radar_placement_loaded
        return result

    def __deepcopy__(self, memo):
        # The immutable resource files share their lifetime owner; mutable
        # preview arrays are copied. Never deepcopy TemporaryDirectory itself.
        result = self.__copy__()
        memo[id(self)] = result
        result.preview_meshes = deepcopy(self.preview_meshes, memo)
        return result

    def __reduce_ex__(self, _protocol):
        files = None
        if self.source_path is not None:
            try:
                _, files = collect_scene_assets(
                    self.source_path,
                    preserve_layout=True,
                    xml_payload=self.portable_xml,
                    max_xml_bytes=MAX_SCENE_XML_BYTES,
                )
            except (OSError, ValueError, ET.ParseError):
                # Portable export can reject assets that the simulator uses.
                pass
        if files is None:
            files = _runtime_serialization_files(self)
            if files is None:
                return _restore_inline_scene, (self.portable_xml, self.source_name)
        sidecar = _read_scene_radar_sidecar(self)
        if sidecar is not None:
            files["scene/radars.json"] = sidecar
        if sum(map(len, files.values())) > SCENE_ZIP_LIMITS.max_zip_total_bytes:
            raise ValueError("scene resources exceed the serialization size limit")
        stream = BytesIO()
        # Stored entries cannot turn a valid local mesh into a compression-ratio
        # violation when the receiving process imports the serialized scene.
        with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
            for name, payload in files.items():
                archive.writestr(name, payload)
        return _restore_archived_scene, (stream.getvalue(), self.source_name)


def _runtime_serialization_files(scene):
    root = _runtime_xml_root(scene)
    files = {}
    assets = {}
    remaining = SCENE_ZIP_LIMITS.max_zip_total_bytes
    for node, value in _filename_references(root):
        path = Path(value)
        if path not in assets:
            if len(assets) >= SCENE_ZIP_LIMITS.max_zip_members - 2:
                raise ValueError("scene contains too many assets to serialize")
            size_limit = min(remaining, SCENE_ZIP_LIMITS.max_zip_member_bytes)
            with path.open("rb") as handle:
                size = os.fstat(handle.fileno()).st_size
                if size > size_limit:
                    raise ValueError("scene resources exceed the serialization size limit")
                payload = handle.read(size + 1)
            if len(payload) != size:
                raise OSError(f"Scene asset changed while serializing: {path}")
            remaining -= size
            extension = path.suffix[1:]
            suffix = "." + extension if extension.isascii() and extension.isalnum() else ""
            relative = f"assets/{len(assets)}{suffix}"
            assets[path] = relative
            files[f"scene/{relative}"] = payload
        node.set("value", assets[path])
    if not files:
        return None
    files["scene/scene.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return files


def _restore_inline_scene(payload, source_name):
    scene, _ = load_scene_xml(payload, filename="scene.xml")
    scene.source_name = source_name
    return scene


def _restore_archived_scene(payload, source_name):
    scene, _ = load_scene_xml(
        payload,
        filename="scene.zip",
        max_zip_bytes=SCENE_ZIP_LIMITS.max_zip_total_bytes + 1024**2,
    )
    scene.source_name = source_name
    return scene


def _tag(element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _namespace(root) -> str:
    return root.tag.rsplit("}", 1)[0] + "}" if root.tag.startswith("{") else ""


def _object_shapes(root):
    """Yield scene object shapes in document order with their XML element indices."""
    for element_index, element in enumerate(root.iter()):
        if _tag(element) == "shape" and element.get("type") not in {"shapegroup", "instance"}:
            yield element_index, element


def _xml_root(payload: bytes, max_bytes: int):
    if len(payload) > max_bytes:
        raise ValueError(f"scene XML exceeds the {max_bytes // 1024**2} MiB size limit")
    try:
        root = ET.fromstring(payload.decode("utf-8"))
    except (UnicodeDecodeError, ET.ParseError) as exc:
        raise ValueError("scene XML must be well-formed UTF-8") from exc
    if _tag(root) != "scene":
        raise ValueError("scene XML root element must be <scene>")
    if any(_tag(node) == "include" for node in root.iter()):
        raise ValueError("XML includes are unsupported in portable scenes")
    return root


def _runtime_xml_root(scene_xml):
    limit = MAX_SCENE_XML_BYTES
    if isinstance(scene_xml, _SceneXML):
        # Asset paths are expanded after checking the original XML size.
        limit = max(limit, len(scene_xml))
    return _xml_root(scene_xml, limit)


def _filename_references(root, *, recursive=True):
    nodes = root.iter() if recursive else iter(root)
    for node in nodes:
        if _tag(node) == "string" and node.get("name") == "filename":
            value = node.get("value", "")
            if not value:
                raise ValueError("scene filename references must be non-empty")
            yield node, value


def _scene_zip_filename(value):
    return portable_relative_path(
        PurePosixPath(value).as_posix(), label="scene ZIP filename", windows_names=True
    )


def _zip_scene_path(files):
    scenes = [relative for relative in files if _is_scene_document(relative)]
    if len(scenes) != 1:
        raise ValueError("scene ZIP must contain exactly one XML scene and its assets")
    return scenes[0]


def _zip_asset_name(scene, value, files):
    relative = _scene_zip_filename(value)
    if scene.parent / relative not in files:
        raise FileNotFoundError(f"Referenced scene asset was not found: {value}")
    return relative.as_posix()


def load_scene_xml(
    source: str | Path | bytes | bytearray | BytesIO,
    *,
    filename: str | None = None,
    max_xml_bytes: int = MAX_SCENE_XML_BYTES,
    max_zip_bytes: int = MAX_SCENE_ZIP_BYTES,
    cancel_check=None,
) -> tuple[bytes, str]:
    """Resolve XML filenames beside their source, or import one XML/assets ZIP.

    The returned bytes use absolute filenames only for runtime loading. Their
    original XML/path remain attached for portable bundle publication. ZIP paths
    and references must stay within the extracted scene directory.
    """
    _check_cancelled(cancel_check)
    if isinstance(source, _SceneXML):
        return source, filename or source.source_name
    path = Path(source).expanduser().resolve() if isinstance(source, (str, Path)) else None
    name = filename or (path.name if path is not None else "scene.xml")
    suffix = Path(name).suffix.casefold()
    if suffix not in {".xml", ".zip"}:
        raise ValueError("dynamic scene must be an .xml file or a scene .zip")
    limit = max_zip_bytes if suffix == ".zip" else max_xml_bytes
    if path is not None:
        if path.stat().st_size > limit:
            raise ValueError(
                f"scene {suffix[1:].upper()} exceeds the {limit // 1024**2} MiB size limit"
            )
        payload = path.read_bytes()
    else:
        payload = source.getvalue() if isinstance(source, BytesIO) else bytes(source)
    if len(payload) > limit:
        raise ValueError(
            f"scene {suffix[1:].upper()} exceeds the {limit // 1024**2} MiB size limit"
        )
    owner = None
    files = frozenset()
    archive_scene = None
    if suffix == ".zip":
        owner = TemporaryDirectory(prefix="hermes-scene-")
        try:
            directory = Path(owner.name)
            files = frozenset(
                extract_bundle_zip(
                    BytesIO(payload), directory, limits=SCENE_ZIP_LIMITS, cancel_check=cancel_check
                )
            )
            _check_cancelled(cancel_check)
            archive_scene = _zip_scene_path(files)
            path = directory / archive_scene
            if path.stat().st_size > max_xml_bytes:
                raise ValueError("scene ZIP XML exceeds the XML size limit")
            payload = path.read_bytes()
        except (BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
            owner.cleanup()
            raise ValueError(f"Invalid scene ZIP: {exc}") from exc
        except BaseException:
            owner.cleanup()
            raise
    try:
        _check_cancelled(cancel_check)
        root = _xml_root(payload, max_xml_bytes)
        namespace = _namespace(root)
        if namespace:
            for node in root.iter():
                node.tag = node.tag.removeprefix(namespace)
        changed = bool(namespace)
        for node, value in _filename_references(root):
            _check_cancelled(cancel_check)
            if archive_scene is not None:
                resolved = safe_bundle_file(
                    path.parent,
                    _zip_asset_name(archive_scene, value, files),
                    label="scene ZIP asset",
                    missing_kind="scene asset",
                )
            else:
                resolved = Path(value)
                if path is not None:
                    resolved = (path.parent / resolved).resolve()
                elif not resolved.is_absolute():
                    raise ValueError(
                        "XML with relative assets needs an XML filesystem path or a ZIP upload"
                    )
                if not resolved.is_file():
                    raise FileNotFoundError(f"Referenced scene asset was not found: {value}")
            if str(resolved) != value:
                node.set("value", str(resolved))
                changed = True
        runtime = ET.tostring(root, encoding="utf-8", xml_declaration=True) if changed else payload
        result = _SceneXML(
            runtime,
            source_path=path,
            portable_xml=payload,
            source_name=Path(name).name,
            owner=owner,
        )
        if archive_scene is not None and archive_scene.with_name("radars.json") in files:
            result.radar_sidecar_path = path.with_name("radars.json")
        return result, result.source_name
    except BaseException:
        if owner is not None:
            owner.cleanup()
        raise


def _parse_radar_sidecar(payload):
    if len(payload) > _MAX_RADAR_SIDECAR_BYTES:
        raise ValueError("Radar placement file exceeds 64 KiB")
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Unsupported radar placement file")
    records = data.get("radars")
    if not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError("A scene must contain exactly one radar")
    from .scene_editing import RadarPlacement

    try:
        return RadarPlacement(**records[0])
    except TypeError as exc:
        raise ValueError(f"Invalid radar placement record: {exc}") from exc


def scene_zip_radar_placement(path: Path):
    """Validate the scene document and read radar metadata without extracting assets."""
    if path.stat().st_size > MAX_SCENE_ZIP_BYTES:
        raise ValueError(f"scene ZIP exceeds the {MAX_SCENE_ZIP_BYTES // 1024**2} MiB size limit")
    try:
        with ZipFile(path) as archive:
            files = {
                relative: member
                for member, relative in validated_zip_members(archive, SCENE_ZIP_LIMITS)
                if not member.is_dir()
            }
            scene = _zip_scene_path(files)
            if files[scene].file_size > MAX_SCENE_XML_BYTES:
                raise ValueError("scene ZIP XML exceeds the XML size limit")
            root = _xml_root(archive.read(files[scene]), MAX_SCENE_XML_BYTES)
            for _, value in _filename_references(root):
                _zip_asset_name(scene, value, files)
            sidecar = files.get(scene.with_name("radars.json"))
            if sidecar is None:
                return None
            if sidecar.file_size > _MAX_RADAR_SIDECAR_BYTES:
                raise ValueError("Radar placement file exceeds 64 KiB")
            return _parse_radar_sidecar(archive.read(sidecar))
    except (BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise ValueError(f"Invalid scene ZIP: {exc}") from exc


def _read_scene_radar_sidecar(source):
    sidecar = source.radar_sidecar_path
    if sidecar is None:
        return None
    with sidecar.open("rb") as handle:
        payload = handle.read(_MAX_RADAR_SIDECAR_BYTES + 1)
    if len(payload) > _MAX_RADAR_SIDECAR_BYTES:
        raise ValueError("Radar placement file exceeds 64 KiB")
    return payload


def scene_radar_placement(scene_xml):
    """Read and validate the single radar sidecar retained by a scene ZIP."""
    source, _ = load_scene_xml(scene_xml)
    if source.radar_placement_loaded:
        return source.radar_placement
    payload = _read_scene_radar_sidecar(source)
    radar = None if payload is None else _parse_radar_sidecar(payload)
    source.radar_placement = radar
    source.radar_placement_loaded = True
    return radar


def edit_scene_xml(
    scene_xml: bytes, edit: Callable[[ET.Element], None], *, preserve_geometry=False
) -> bytes:
    """Edit runtime and portable XML together while retaining imported assets."""
    source, _ = load_scene_xml(scene_xml)
    runtime = _runtime_xml_root(source)
    portable = _xml_root(source.portable_xml, MAX_SCENE_XML_BYTES)
    edit(runtime)
    edit(portable)
    portable_xml = ET.tostring(portable, encoding="utf-8", xml_declaration=True)
    if len(portable_xml) > MAX_SCENE_XML_BYTES:
        raise ValueError(f"Edited scene XML exceeds {MAX_SCENE_XML_BYTES // 1024**2} MiB")
    result = _SceneXML(
        ET.tostring(runtime, encoding="utf-8", xml_declaration=True),
        source_path=source.source_path,
        portable_xml=portable_xml,
        source_name=source.source_name,
        owner=source.owner,
    )
    result.radar_sidecar_path = source.radar_sidecar_path
    result.radar_placement = source.radar_placement
    result.radar_placement_loaded = source.radar_placement_loaded
    if preserve_geometry:
        result.geometry_key = source.geometry_key
        if source.preview_meshes is not None:
            shapes = [shape for _, shape in _object_shapes(runtime)]
            meshes = []
            for original in source.preview_meshes:
                mesh = dict(original)
                shape = shapes[mesh["object_index"]]
                mesh["material"] = next(
                    (
                        node.get("id", "Unspecified")
                        for node in shape
                        if _tag(node) == "ref" and node.get("name") == "bsdf"
                    ),
                    "Unspecified",
                )
                meshes.append(mesh)
            result.preview_meshes = tuple(meshes)
    return result


def add_portable_scene(writer, path, payload, *, validate_only=False):
    try:
        return writer.add_scene(
            path, preserve_layout=True, xml_payload=payload, validate_only=validate_only
        )
    except (OSError, ValueError, ET.ParseError) as exc:
        raise SceneExportError(f"Scene cannot be exported as a portable bundle: {exc}") from exc


def validate_scene_export(scene_xml) -> None:
    """Check portable-bundle rules, independently of simulation eligibility."""
    if scene_xml is None:
        return
    from bundle_prepare.writer import BundleWriter

    source, _ = load_scene_xml(scene_xml)
    if source.source_path is not None:
        add_portable_scene(
            BundleWriter(), source.source_path, source.portable_xml, validate_only=True
        )
    else:
        with TemporaryDirectory(prefix="hermes-scene-check-") as directory:
            path = Path(directory) / "scene.xml"
            path.write_bytes(source.portable_xml)
            add_portable_scene(BundleWriter(), path, source.portable_xml, validate_only=True)


def scene_preview_meshes(scene_xml: bytes, *, cancel_check=None) -> tuple[dict, ...]:
    """Read PLY/OBJ preview triangles with Mitsuba's exact to_world transform."""
    _check_cancelled(cancel_check)
    if isinstance(scene_xml, _SceneXML) and scene_xml.preview_meshes is not None:
        return scene_xml.preview_meshes
    root = _runtime_xml_root(scene_xml)
    object_indices = {shape: index for index, (_, shape) in enumerate(_object_shapes(root))}
    meshes = []
    vertex_total = face_total = 0
    for index, shape in enumerate(root):
        if _tag(shape) != "shape" or shape.get("type") not in {"ply", "obj"}:
            continue
        _check_cancelled(cancel_check)
        import mitsuba as mi

        if mi.variant() is None:
            from sionna.rt import load_scene_from_string

            load_scene_from_string('<scene version="2.1.0"/>')
        geometry = deepcopy(shape)
        geometry.set("version", root.get("version", "3.0.0"))
        material = "Unspecified"
        for child in list(geometry):
            if _tag(child) == "ref" and child.get("name") == "bsdf":
                material = child.get("id", material)
            if _tag(child) in {"ref", "bsdf", "emitter", "medium"}:
                geometry.remove(child)
        try:
            _, filename = next(_filename_references(geometry, recursive=False), (None, None))
            if filename is not None:
                path = Path(filename)
                if shape.get("type") == "ply":
                    _preflight_ply(path)
                else:
                    with path.open("rb") as handle:
                        if (
                            os.fstat(handle.fileno()).st_size
                            > SCENE_ZIP_LIMITS.max_zip_member_bytes
                        ):
                            raise ValueError("Scene OBJ exceeds the preview file-size limit")
                        count_obj_geometry(
                            handle,
                            label="Scene preview",
                            max_vertices=_MAX_PREVIEW_VERTICES,
                            max_triangles=_MAX_PREVIEW_FACES,
                            used_vertices=vertex_total,
                            used_triangles=face_total,
                            cancel_check=cancel_check,
                        )
            _check_cancelled(cancel_check)
            mesh = mi.load_string(ET.tostring(geometry, encoding="unicode"))
            _check_cancelled(cancel_check)
            if (
                mesh.vertex_count() > _MAX_PREVIEW_VERTICES
                or mesh.face_count() > _MAX_PREVIEW_FACES
            ):
                raise ValueError("scene mesh exceeds preview geometry limits")
            vertex_total += int(mesh.vertex_count())
            face_total += int(mesh.face_count())
            if vertex_total > _MAX_PREVIEW_VERTICES or face_total > _MAX_PREVIEW_FACES:
                raise ValueError("scene exceeds preview geometry limits")
            parameters = mi.traverse(mesh)
            vertices = np.asarray(parameters["vertex_positions"], dtype=float).reshape(-1, 3)
            faces = np.asarray(parameters["faces"], dtype=np.int64).reshape(-1, 3)
        except RuntimeError as exc:
            raise ValueError(f"Cannot preview scene mesh {shape.get('id', index)}: {exc}") from exc
        if vertices.size == 0 or faces.size == 0 or not np.all(np.isfinite(vertices)):
            raise ValueError("scene mesh must contain finite vertices and triangles")
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        meshes.append(
            {
                "id": shape.get("id", f"scene_mesh_{index}"),
                "object_index": object_indices[shape],
                "asset_file": filename,
                "material": material,
                "vertices": vertices,
                "faces": faces,
                "translate": (lower + upper) / 2,
                "scale": (upper - lower) / 2,
            }
        )
    result = tuple(meshes)
    if isinstance(scene_xml, _SceneXML):
        scene_xml.preview_meshes = result
    return result


def _preflight_ply(path: Path) -> None:
    """Bound PLY header counts before the native mesh loader allocates buffers."""
    with path.open("rb") as handle:
        remaining = 64 * 1024
        while remaining > 0:
            line = handle.readline(remaining + 1)
            remaining -= len(line)
            if not line or remaining < 0:
                break
            tokens = line.strip().split()
            if tokens == [b"end_header"]:
                return
            if len(tokens) == 3 and tokens[:2] in ([b"element", b"vertex"], [b"element", b"face"]):
                limit = _MAX_PREVIEW_VERTICES if tokens[1] == b"vertex" else _MAX_PREVIEW_FACES
                if not 0 < int(tokens[2]) <= limit:
                    raise ValueError("scene PLY exceeds preview geometry limits")
    raise ValueError("scene PLY has a missing or oversized header")
