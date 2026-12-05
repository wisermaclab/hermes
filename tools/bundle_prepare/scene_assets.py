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


def collect_scene_assets(source, *, preserve_layout=False, xml_payload=None, include_data=True):
    """Validate references and optionally read a portable XML/OBJ/MTL file graph.

    With include_data=False, opaque mesh/texture bytes are not read. Textual
    dependency files are still traversed, so import and export reject the same
    missing, external, cyclic, oversized, and colliding resources.
    """
    source = Path(source).absolute()
    source_root = source.parent.resolve()
    source = source_root / source.name
    assets = {}
    visiting = set()
    output_names = {}
    files = {}

    def visit(path):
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
        payload = (
            xml_payload
            if xml_payload is not None and resolved == source
            else (
                resolved.read_bytes()
                if include_data
                or not preserve_layout
                or resolved.suffix.lower() in {".xml", ".obj", ".mtl"}
                else b""
            )
        )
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
            if len(payload) > 2 * 1024**2:
                raise ValueError("Scene XML exceeds 2 MiB")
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
                    line = "mtllib " + " ".join(reference(v) for v in tokens[1:])
                elif tokens and (
                    tokens[0].lower().startswith("map_")
                    or tokens[0].lower() in {"bump", "disp", "decal", "refl"}
                ):
                    line = " ".join(tokens[:-1] + [reference(tokens[-1])])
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
