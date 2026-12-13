# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Wireless System Research Group, McMaster University

"""Move legacy environment sidecars into their v3 descriptor owners."""

from __future__ import annotations

from .contract import read_json
from .paths import safe_bundle_file


def _assign(mapping, key, value, label):
    if key in mapping and mapping[key] != value:
        raise ValueError(f"Conflicting {label}")
    mapping[key] = value


def merge_environment(root, descriptor) -> None:
    """Consume a staged environment sidecar without dropping unknown metadata."""
    value = descriptor.get("environment")
    if value is None:
        return
    path = safe_bundle_file(root, value, label="environment")
    environment = read_json(path)
    if not isinstance(environment, dict):
        raise ValueError("environment must contain a JSON object")
    environment = dict(environment)
    scene = descriptor.setdefault("scene", {})
    for key in ("scene_path", "scene_file"):
        alias = environment.pop(key, None)
        if alias is not None:
            resolved = safe_bundle_file(root, alias, label=f"environment {key}")
            canonical = resolved.relative_to(root.resolve()).as_posix()
            if (
                scene.get("file") is not None
                and safe_bundle_file(root, scene["file"], label="scene.file") != resolved
            ):
                raise ValueError("Conflicting scene declarations")
            scene["file"] = canonical
    for old, group, key in (
        ("target_geometry", "target", "mesh"),
        ("target_material", "target", "material"),
        ("target_anchor_m", "target", "anchor_m"),
        ("motion_parameters", "motion", "parameters"),
        ("motion_mesh", "motion", "evaluated_mesh"),
        ("motion_time_window", "motion", "time_window"),
        ("motion_coordinate_settings", "motion", "coordinate_settings"),
    ):
        if old in environment:
            _assign(descriptor.setdefault(group, {}), key, environment.pop(old), f"{group}.{key}")
    if "human_position_m" in environment:
        placement = descriptor.setdefault("motion", {}).setdefault("placement", {})
        _assign(
            placement,
            "position_m",
            environment.pop("human_position_m"),
            "motion placement position",
        )
        _assign(
            placement, "yaw_deg", environment.pop("human_yaw_deg", 0.0), "motion placement yaw"
        )
    source = {}
    for key in (
        "metadata",
        "scene_source",
        "source",
        "coordinate_transform",
        "source_to_world",
        "human_yaw_deg",  # A legacy yaw without position was never applied.
    ):
        if key in environment:
            source[key] = environment.pop(key)
    if source:
        provenance = descriptor.setdefault("provenance", {}).setdefault("scene", {})
        for key, item in source.items():
            _assign(provenance, key, item, f"scene provenance {key}")
    if environment:
        metadata = scene.setdefault("metadata", {})
        for key, item in environment.items():
            _assign(metadata, key, item, f"scene metadata {key}")
    if not scene:
        descriptor.pop("scene")
    descriptor.pop("environment")
    path.unlink()
