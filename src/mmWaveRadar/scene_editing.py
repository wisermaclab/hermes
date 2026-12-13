# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Portable scene material edits and a single radar placement."""

from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import sha256
from io import BytesIO
import json
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .scene_io import (
    _filename_references,
    _namespace,
    _object_shapes,
    _tag,
    edit_scene_xml,
    load_scene_xml,
    scene_radar_placement,
)

# ITU presets covering the GUI's default 60 GHz carrier.
SCENE_MATERIALS = (
    "concrete",
    "plasterboard",
    "wood",
    "glass",
    "ceiling_board",
    "chipboard",
    "marble",
    "metal",
)


@dataclass(frozen=True)
class RadarPlacement:
    name: str = "Radar 1"
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    board_model: str = "IWR6843AOPEVM"

    def __post_init__(self):
        name = str(self.name).strip()
        if not name or len(name) > 80:
            raise ValueError("Give each radar a name of 1–80 characters")
        object.__setattr__(self, "name", name)
        from .radar import get_ti_board_spec

        try:
            board_model = get_ti_board_spec(self.board_model).key
        except KeyError as exc:
            raise ValueError("Choose a supported radar hardware preset") from exc
        object.__setattr__(self, "board_model", board_model)
        for field in ("position_m", "orientation_deg"):
            value = np.asarray(getattr(self, field), dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f"Radar {field} must contain three finite values")
            object.__setattr__(self, field, tuple(map(float, value)))


class SceneProject:
    """An immutable scene snapshot; editing never rewrites the uploaded files."""

    def __init__(self, scene_xml: bytes, radars=None):
        self.scene_xml, self.name = load_scene_xml(scene_xml)
        self.radars = tuple(radars if radars is not None else (RadarPlacement(),))
        if len(self.radars) != 1:
            raise ValueError("A scene must contain exactly one radar")

    @property
    def radar(self):
        return self.radars[0]

    @classmethod
    def load(cls, source, *, filename=None, cancel_check=None):
        scene, _ = load_scene_xml(
            source, filename=filename, max_xml_bytes=2 * 1024**2, cancel_check=cancel_check
        )
        try:
            radar = scene_radar_placement(scene)
            return cls(scene, (radar,) if radar is not None else None)
        except BaseException:
            if scene is not source and scene.owner is not None:
                scene.owner.cleanup()
            raise

    @property
    def objects(self):
        return tuple(obj.copy() for obj in self._object_metadata)

    @cached_property
    def _object_metadata(self):
        root = ET.fromstring(self.scene_xml)
        materials = {node.get("id"): node for node in root.findall("{*}bsdf")}
        result = []
        for index, (_, shape) in enumerate(_object_shapes(root)):
            ref = next(
                (n for n in shape.findall("{*}ref") if n.get("name", "bsdf") == "bsdf"), None
            )
            material = materials.get(ref.get("id")) if ref is not None else shape.find("{*}bsdf")
            kind = material.find("{*}string[@name='type']") if material is not None else None
            scattering = (
                material.find("{*}float[@name='scattering_coefficient']")
                if material is not None
                else None
            )
            parameters = {}
            for key, default in (
                ("relative_permittivity", 1.0),
                ("conductivity", 0.0),
                ("thickness", 0.1),
                ("xpd_coefficient", 0.0),
            ):
                node = (
                    material.find(f"{{*}}float[@name='{key}']") if material is not None else None
                )
                parameters[key] = float(node.get("value")) if node is not None else default
            result.append(
                {
                    "index": index,
                    "name": shape.get("id", f"Object {index + 1}"),
                    "material": (
                        "custom"
                        if material is not None and material.get("type") == "radio-material"
                        else kind.get("value") if kind is not None else None
                    ),
                    "scattering": (
                        float(scattering.get("value")) if scattering is not None else 0.0
                    ),
                    **parameters,
                }
            )
        return tuple(result)

    def with_material(
        self,
        index: int,
        material: str,
        scattering: float = 0.0,
        *,
        relative_permittivity: float = 1.0,
        conductivity: float = 0.0,
        thickness: float = 0.1,
        xpd_coefficient: float = 0.0,
    ):
        if material not in (*SCENE_MATERIALS, "custom"):
            raise ValueError("Choose a supported radio material")
        if not np.isfinite(scattering) or not 0 <= scattering <= 1:
            raise ValueError("Scattering coefficient must be between 0 and 1")
        if not 0 <= index < len(self._object_metadata):
            raise ValueError("Choose an object in this scene")
        parameters = {"thickness": thickness, "xpd_coefficient": xpd_coefficient}
        if material == "custom":
            parameters.update(
                relative_permittivity=relative_permittivity, conductivity=conductivity
            )
        for key, value in parameters.items():
            if not np.isfinite(value):
                raise ValueError(f"Material {key} must be finite")
        if thickness <= 0:
            raise ValueError("Material thickness must be positive")
        if not 0 <= xpd_coefficient <= 1:
            raise ValueError("Cross-polarization coefficient must be between 0 and 1")
        if material == "custom" and (relative_permittivity < 1 or conductivity < 0):
            raise ValueError(
                "Relative permittivity must be at least 1 and conductivity non-negative"
            )

        def edit(root):
            material_id = f"hermes-editor-material-{index}"
            # Avoid reusing an ID supplied by an imported scene.
            ids = {node.get("id") for node in root.iter()}
            while material_id in ids:
                material_id += "_"
            namespace = _namespace(root)
            node = ET.Element(
                namespace + "bsdf",
                type="radio-material" if material == "custom" else "itu-radio-material",
                id=material_id,
            )
            if material != "custom":
                ET.SubElement(node, namespace + "string", name="type", value=material)
            ET.SubElement(
                node, namespace + "float", name="scattering_coefficient", value=f"{scattering:.9g}"
            )
            for key, value in parameters.items():
                ET.SubElement(node, namespace + "float", name=key, value=f"{value:.9g}")
            root.insert(0, node)
            _, shape = list(_object_shapes(root))[index]
            for child in list(shape):
                if _tag(child) == "bsdf" or (
                    _tag(child) == "ref" and child.get("name", "bsdf") == "bsdf"
                ):
                    shape.remove(child)
            ET.SubElement(shape, namespace + "ref", name="bsdf", id=material_id)
            used = {ref.get("id") for ref in root.iter() if _tag(ref) == "ref"}
            for node in root.findall("{*}bsdf"):
                if node.get("id") not in used:
                    root.remove(node)

        return SceneProject(
            edit_scene_xml(self.scene_xml, edit, preserve_geometry=True), self.radars
        )

    def with_radars(self, radars):
        project = SceneProject(self.scene_xml, radars)
        for name in ("_object_metadata", "_xml_fingerprint"):
            if name in self.__dict__:
                project.__dict__[name] = self.__dict__[name]
        return project

    def with_radar(self, radar):
        return self.with_radars((radar,))

    @cached_property
    def _xml_fingerprint(self):
        return sha256(self.scene_xml).digest()

    @cached_property
    def _fingerprint(self):
        radar = json.dumps([asdict(r) for r in self.radars], sort_keys=True).encode()
        return sha256(self._xml_fingerprint + radar).hexdigest()

    def fingerprint(self):
        return self._fingerprint

    def to_zip(self) -> BytesIO:
        """Save edited XML, its imported asset directory and radar placements."""
        scene = self.scene_xml
        if scene.owner is None and any(_filename_references(ET.fromstring(scene))):
            raise ValueError("Import an XML/assets ZIP to export a scene with linked assets")
        output = BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("scene.xml", scene.portable_xml)
            if scene.owner is not None:
                for path in sorted(scene.source_path.parent.rglob("*")):
                    if path == scene.source_path or not path.is_file():
                        continue
                    relative = path.relative_to(scene.source_path.parent)
                    if len(relative.parts) == 1 and relative.name.casefold() == "radars.json":
                        continue
                    archive.write(path, relative.as_posix())
            archive.writestr(
                "radars.json",
                json.dumps(
                    {"schema_version": 1, "radars": [asdict(radar) for radar in self.radars]},
                    indent=2,
                    allow_nan=False,
                ),
            )
        output.seek(0)
        return output
