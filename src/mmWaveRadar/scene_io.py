# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Local XML/asset imports shared by dynamic scenes and their previews."""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np

from bundle_prepare.archives import extract_bundle_zip, ZipExtractionLimits
from bundle_prepare.paths import portable_relative_path, safe_bundle_file
from bundle_prepare.scene_assets import collect_scene_assets

MAX_SCENE_XML_BYTES = 8 * 1024**2
SCENE_ZIP_LIMITS = ZipExtractionLimits(
    max_zip_members=1024,
    max_zip_member_bytes=256 * 1024**2,
    max_zip_total_bytes=512 * 1024**2,
    max_zip_compression_ratio=200.0,
)
_MAX_PREVIEW_VERTICES = 2_000_000
_MAX_PREVIEW_FACES = 4_000_000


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
    preview_meshes: tuple[dict, ...] | None

    def __new__(cls, runtime, *, source_path, portable_xml, source_name, owner=None):
        value = super().__new__(cls, runtime)
        value.source_path = source_path
        value.portable_xml = portable_xml
        value.source_name = source_name
        value.owner = owner
        value.preview_meshes = None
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
        return result

    def __deepcopy__(self, memo):
        # The immutable resource files share their lifetime owner; mutable
        # preview arrays are copied. Never deepcopy TemporaryDirectory itself.
        result = self.__copy__()
        memo[id(self)] = result
        result.preview_meshes = deepcopy(self.preview_meshes, memo)
        return result

    def __reduce_ex__(self, _protocol):
        if self.source_path is None:
            return _restore_inline_scene, (self.portable_xml, self.source_name)
        _, files = collect_scene_assets(
            self.source_path, preserve_layout=True, xml_payload=self.portable_xml
        )
        if sum(map(len, files.values())) > SCENE_ZIP_LIMITS.max_zip_total_bytes:
            raise ValueError("scene resources exceed the serialization size limit")
        stream = BytesIO()
        # Stored entries cannot turn a valid local mesh into a compression-ratio
        # violation when the receiving process imports the serialized scene.
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, payload in files.items():
                archive.writestr(name, payload)
        return _restore_archived_scene, (stream.getvalue(), self.source_name)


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


def load_scene_xml(
    source: str | Path | bytes | bytearray | BytesIO,
    *,
    filename: str | None = None,
    max_xml_bytes: int = MAX_SCENE_XML_BYTES,
    max_zip_bytes: int = 128 * 1024**2,
) -> tuple[bytes, str]:
    """Resolve XML filenames beside their source, or import one XML/assets ZIP.

    The returned bytes use absolute filenames only for runtime loading. Their
    original XML/path remain attached for portable bundle publication. ZIP paths
    and references must stay within the extracted scene directory.
    """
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
    try:
        if suffix == ".zip":
            owner = TemporaryDirectory(prefix="hermes-scene-")
            directory = Path(owner.name)
            extract_bundle_zip(BytesIO(payload), directory, limits=SCENE_ZIP_LIMITS)
            candidates = [
                p
                for p in directory.rglob("*")
                if p.is_file()
                and p.suffix.casefold() == ".xml"
                and "__MACOSX" not in p.relative_to(directory).parts
                and not p.name.startswith("._")
            ]
            if len(candidates) != 1:
                raise ValueError("scene ZIP must contain exactly one XML scene and its assets")
            path = candidates[0]
            if path.stat().st_size > max_xml_bytes:
                raise ValueError("scene ZIP XML exceeds the XML size limit")
            payload = path.read_bytes()
        root = _xml_root(payload, max_xml_bytes)
        if path is not None:
            # Apply the writer's full dependency policy before simulation,
            # including references inside OBJ/MTL files and export size limits.
            collect_scene_assets(
                path, preserve_layout=True, xml_payload=payload, include_data=False
            )
        changed = False
        for node in root.iter():
            if _tag(node) != "string" or node.get("name") != "filename":
                continue
            value = node.get("value", "")
            if not value:
                raise ValueError("scene filename references must be non-empty")
            if path is None:
                raise ValueError("XML with assets needs an XML filesystem path or a ZIP upload")
            if Path(value).is_absolute():
                try:
                    relative_name = Path(value).resolve().relative_to(path.parent).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        "Scene assets must remain within the source directory"
                    ) from exc
            else:
                relative_name = Path(value).as_posix()
            relative = portable_relative_path(
                relative_name, label="scene asset filename", windows_names=True
            )
            resolved = safe_bundle_file(
                path.parent, relative.as_posix(), label="scene asset", missing_kind="scene asset"
            )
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
        return result, result.source_name
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        if owner is not None:
            owner.cleanup()
        raise ValueError(f"Invalid scene ZIP: {exc}") from exc
    except BaseException:
        if owner is not None:
            owner.cleanup()
        raise


def scene_preview_meshes(scene_xml: bytes) -> tuple[dict, ...]:
    """Read PLY/OBJ preview triangles with Mitsuba's exact to_world transform."""
    if isinstance(scene_xml, _SceneXML) and scene_xml.preview_meshes is not None:
        return scene_xml.preview_meshes
    root = _xml_root(scene_xml, MAX_SCENE_XML_BYTES)
    meshes = []
    vertex_total = face_total = 0
    for index, shape in enumerate(root):
        if _tag(shape) != "shape" or shape.get("type") not in {"ply", "obj"}:
            continue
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
            filename = next(
                (
                    node.get("value")
                    for node in geometry
                    if _tag(node) == "string" and node.get("name") == "filename"
                ),
                None,
            )
            if filename is not None and shape.get("type") == "ply":
                _preflight_ply(Path(filename))
            mesh = mi.load_string(ET.tostring(geometry, encoding="unicode"))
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
