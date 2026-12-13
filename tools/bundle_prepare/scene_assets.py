# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""One asset graph policy shared by scene import, export, and serialization."""

from hashlib import sha256
import os
from pathlib import Path
import re
import shlex
import xml.etree.ElementTree as ET

from .paths import portable_relative_path, safe_bundle_file

_MAX_OBJ_LINE_BYTES = 4 * 1024**2


def count_obj_geometry(
    handle,
    *,
    label,
    max_vertices,
    max_triangles,
    used_vertices=0,
    used_triangles=0,
    cancel_check=None,
):
    """Count one OBJ against geometry limits that can include earlier meshes."""
    vertices = triangles = 0
    line_number = 0
    while raw_line := handle.readline(_MAX_OBJ_LINE_BYTES + 1):
        line_number += 1
        if cancel_check is not None and line_number % 1024 == 0 and cancel_check():
            raise InterruptedError("Scene import cancelled")
        if len(raw_line) > _MAX_OBJ_LINE_BYTES:
            raise ValueError(f"{label} line {line_number} exceeds the 4 MiB line-size limit")
        parts = raw_line.partition(b"#")[0].split()
        if not parts:
            continue
        if parts[0] == b"v":
            vertices += 1
            if used_vertices + vertices > max_vertices:
                raise ValueError(f"{label} exceeds the {max_vertices:,}-vertex limit")
        elif parts[0] == b"f":
            if len(parts) < 4:
                raise ValueError(f"Invalid {label} face at line {line_number}")
            triangles += len(parts) - 3
            if used_triangles + triangles > max_triangles:
                raise ValueError(f"{label} exceeds the {max_triangles:,}-triangle limit")
    return vertices, triangles


def collect_scene_assets(
    source,
    *,
    preserve_layout=False,
    xml_payload=None,
    include_data=True,
    max_xml_bytes=2 * 1024**2,
    cancel_check=None,
):
    """Validate references and optionally read a portable XML/OBJ/MTL file graph.

    With include_data=False, opaque mesh/texture bytes are not read. Textual
    dependency files are still traversed, so import and export reject the same
    missing, external, cyclic, oversized, and colliding resources. Import
    can set a higher XML limit than the portable bundle format.
    """
    source = Path(source).absolute()
    source_root = source.parent.resolve()
    source = source_root / source.name
    assets = {}
    visiting = set()
    output_names = {}
    files = {}

    def visit(path):
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Scene import cancelled")
        name = path.relative_to(source_root).as_posix()
        resolved = safe_bundle_file(
            source_root, name, label="Scene asset", missing_kind="scene asset"
        )
        if resolved in assets:
            return assets[resolved]
        if resolved in visiting:
            raise ValueError("Cyclic scene asset references are unsupported")
        if resolved.stat().st_size > 256 * 1024**2:
            raise ValueError("A scene asset exceeds 256 MiB")
        if xml_payload is not None and resolved == source:
            payload = xml_payload
        elif (
            include_data
            or not preserve_layout
            or resolved.suffix.lower() in {".xml", ".obj", ".mtl"}
        ):
            payload = resolved.read_bytes()
        else:
            # Check readability in preflight without loading large meshes or textures.
            with resolved.open("rb"):
                payload = b""
        output_name = (
            (
                "scene/scene.xml"
                if resolved == source and resolved.suffix.lower() == ".xml"
                else f"scene/{name}"
            )
            if preserve_layout
            else None
        )
        visiting.add(resolved)

        def reference(value):
            if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value):
                raise ValueError("Remote scene assets are unsupported")
            if preserve_layout and Path(value).is_absolute():
                absolute = Path(value).resolve()
                try:
                    value = portable_relative_path(
                        absolute.relative_to(source_root).as_posix(),
                        label="Scene asset reference",
                        windows_names=True,
                    ).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        "Scene assets must remain within the source directory"
                    ) from exc
                child = visit(source_root / value)
            else:
                relative = portable_relative_path(
                    Path(value).as_posix() if preserve_layout else value,
                    label="Scene asset reference",
                    windows_names=preserve_layout,
                )
                child = visit(resolved.parent / relative)
            return (
                os.path.relpath(child, Path(output_name).parent).replace(os.sep, "/")
                if preserve_layout
                else Path(child).name
            )

        if resolved.suffix.lower() == ".xml":
            if len(payload) > max_xml_bytes:
                raise ValueError(f"Scene XML exceeds {max_xml_bytes // 1024**2} MiB")
            tree = ET.fromstring(payload)
            for node in tree.iter():
                tag = node.tag.rsplit("}", 1)[-1]
                if tag == "include":
                    raise ValueError("XML includes are unsupported in portable bundles")
                if tag == "string" and node.get("name") == "filename":
                    value = node.get("value", "")
                    if not value:
                        raise ValueError("scene filename references must be non-empty")
                    node.set("value", reference(value))
            payload = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            if len(payload) > max_xml_bytes:
                raise ValueError(f"Rewritten scene XML exceeds {max_xml_bytes // 1024**2} MiB")
        elif resolved.suffix.lower() in {".obj", ".mtl"}:
            lines = []
            for line in payload.decode("utf-8").splitlines():
                # OBJ object/group/material names are free text. Quotes in
                # those names are not shell syntax and must be preserved.
                keyword = line.lstrip().split(maxsplit=1)
                command = keyword[0].lower() if keyword else ""
                dependency = (
                    command == "mtllib"
                    or command.startswith("map_")
                    or command in {"bump", "disp", "decal", "refl"}
                )
                tokens = shlex.split(line, comments=True) if dependency else []
                if tokens and command == "mtllib":
                    references = [reference(value) for value in tokens[1:]]
                    if references != tokens[1:]:
                        line = shlex.join(["mtllib", *references])
                elif tokens and (
                    tokens[0].lower().startswith("map_")
                    or tokens[0].lower() in {"bump", "disp", "decal", "refl"}
                ):
                    rewritten = reference(tokens[-1])
                    if rewritten != tokens[-1]:
                        line = shlex.join([*tokens[:-1], rewritten])
                lines.append(line)
            payload = ("\n".join(lines) + "\n").encode()
        name = output_name or f"scene/{sha256(payload).hexdigest()[:16]}{resolved.suffix.lower()}"
        visiting.remove(resolved)
        if name.casefold() in output_names and output_names[name.casefold()] != name:
            raise ValueError("Scene asset names collide on case-insensitive filesystems")
        output_names[name.casefold()] = name
        assets[resolved] = name
        if name in files and files[name] != payload:
            raise ValueError("Scene asset name collision")
        files[name] = payload
        return name

    scene = visit(source)
    return {"file": scene, "assets": sorted(set(assets.values()) - {scene})}, files
