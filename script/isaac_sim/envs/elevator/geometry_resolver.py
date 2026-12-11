"""Pure elevator structural-geometry resolver.

The source yaml owns one ``geometry`` block.  Builders consume only the
resolved dictionaries returned here, so wall/door/cabin/hall placement cannot
silently read different copies of the same physical dimension.

This module intentionally has no Isaac Sim or pxr dependency.
"""

from __future__ import annotations

import copy
import math
from typing import Any


SOURCE_SCHEMA_VERSION = 2
RESOLVED_GEOMETRY_VERSION = 1
LANDING_DOOR_VARIANTS = frozenset({"center"})
DOOR_CABIN_COMPATIBILITY = {
    "center": "center",
    "single_side": "side",
    "two_side": "two_speed",
}
_TOLERANCE = 1.0e-9


def _mapping(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping, got {type(value).__name__}")
    return value


def _positive(value: Any, path: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} must be a finite positive number") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{path} must be finite and positive, got {result!r}")
    return result


def _non_negative(value: Any, path: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} must be a finite non-negative number") from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{path} must be finite and non-negative, got {result!r}")
    return result


def _is_skip(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and value.lower() in {"none", "null", "off", "skip"}
    )


def _selected(selection: dict, key: str) -> str | None:
    value = selection.get(key)
    if _is_skip(value):
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"selection.{key} must be a variant string or null, got {value!r}")
    return value


def _catalog_entry(spec: dict, group: str, variant: str) -> dict:
    catalog = _mapping(spec.get(group), group)
    entry = catalog.get(variant)
    if not isinstance(entry, dict):
        raise ValueError(f"selection.{group} references missing {group}.{variant}")
    return entry


def _legacy_value(candidates: list[tuple[str, Any]], semantic: str) -> float:
    if not candidates:
        raise ValueError(f"legacy spec cannot resolve {semantic}: no candidate field")
    parsed = [(path, _positive(value, path)) for path, value in candidates]
    reference = parsed[0][1]
    conflicts = [(path, value) for path, value in parsed
                 if not math.isclose(value, reference, rel_tol=0.0, abs_tol=_TOLERANCE)]
    if conflicts:
        rendered = ", ".join(f"{path}={value:.9g}" for path, value in parsed)
        raise ValueError(
            f"legacy geometry conflict for {semantic}: {rendered}. "
            f"Set one canonical geometry.{semantic} value instead of choosing automatically."
        )
    return reference


def _legacy_doorway_width(spec: dict, door_variant: str | None) -> tuple[str, float] | None:
    if door_variant is None:
        return None
    params = _catalog_entry(spec, "door", door_variant)
    if door_variant == "center":
        return "door.center.panel_width*2", 2.0 * _positive(
            params.get("panel_width"), "door.center.panel_width")
    if door_variant == "single_side":
        return "door.single_side.side_width", _positive(
            params.get("side_width"), "door.single_side.side_width")
    if door_variant == "two_side":
        front = _positive(params.get("front_width"), "door.two_side.front_width")
        rear = _positive(params.get("rear_width"), "door.two_side.rear_width")
        return "door.two_side.front_width+rear_width", front + rear
    raise ValueError(f"no doorway-width adapter for door variant {door_variant!r}")


def _legacy_geometry(spec: dict, selection: dict) -> dict:
    """Convert an internally-consistent legacy spec to the canonical input shape.

    This adapter is deliberately strict: conflicting duplicates are a migration
    error, not an opportunity to guess which component was intended to win.
    """
    wall_variant = _selected(selection, "wall")
    door_variant = _selected(selection, "door")
    cabin_variant = _selected(selection, "cabin")

    wall_params = (_catalog_entry(spec, "wall", wall_variant)
                   if wall_variant is not None else None)
    cabin_params = (_catalog_entry(spec, "cabin", cabin_variant)
                    if cabin_variant is not None else None)
    door_common = _mapping((spec.get("door") or {}).get("common") or {}, "door.common")
    exterior = spec.get("exterior") or {}

    width_candidates: list[tuple[str, Any]] = []
    height_candidates: list[tuple[str, Any]] = []
    wall_t_candidates: list[tuple[str, Any]] = []
    if wall_params is not None:
        opening = _mapping(wall_params.get("opening"), f"wall.{wall_variant}.opening")
        width_candidates.append((f"wall.{wall_variant}.opening.width", opening.get("width")))
        height_candidates.append((f"wall.{wall_variant}.opening.height", opening.get("height")))
        wall_t_candidates.append((f"wall.{wall_variant}.thickness", wall_params.get("thickness")))
    door_width = _legacy_doorway_width(spec, door_variant)
    if door_width is not None:
        width_candidates.append(door_width)
        if "height" in door_common:
            height_candidates.append(("door.common.height", door_common["height"]))
        if "wall_thickness" in door_common:
            wall_t_candidates.append(("door.common.wall_thickness", door_common["wall_thickness"]))
    if cabin_params is not None:
        width_candidates.append(
            (f"cabin.{cabin_variant}.door_opening", cabin_params.get("door_opening")))
        height_candidates.append(
            (f"cabin.{cabin_variant}.door_height", cabin_params.get("door_height")))

    if "right_wall_inner_x" in exterior:
        width_candidates.append(
            ("exterior.right_wall_inner_x*2",
             2.0 * _positive(exterior["right_wall_inner_x"],
                             "exterior.right_wall_inner_x")))
    if "door_head_z" in exterior:
        height_candidates.append(("exterior.door_head_z", exterior["door_head_z"]))
    if "wall_t_half" in exterior:
        wall_t_candidates.append(
            ("exterior.wall_t_half*2",
             2.0 * _positive(exterior["wall_t_half"], "exterior.wall_t_half")))

    doorway = {
        "width": _legacy_value(width_candidates, "doorway.width"),
        "height": _legacy_value(height_candidates, "doorway.height"),
    }
    geometry: dict[str, Any] = {"doorway": doorway}

    if wall_params is not None:
        floor = _mapping(wall_params.get("floor"), f"wall.{wall_variant}.floor")
        wall_height = _positive(wall_params.get("height"), f"wall.{wall_variant}.height")
        if "wall_top_z" in exterior:
            _legacy_value(
                [(f"wall.{wall_variant}.height", wall_height),
                 ("exterior.wall_top_z", exterior["wall_top_z"])],
                "wall.height",
            )
        geometry["wall"] = {
            "width": _positive(wall_params.get("width"), f"wall.{wall_variant}.width"),
            "height": wall_height,
            "thickness": _legacy_value(wall_t_candidates, "wall.thickness"),
        }
        geometry["hall_floor"] = {
            "width": _positive(floor.get("width"), f"wall.{wall_variant}.floor.width"),
            "depth": _positive(floor.get("depth"), f"wall.{wall_variant}.floor.depth"),
            "thickness": _positive(
                floor.get("thickness"), f"wall.{wall_variant}.floor.thickness"),
        }

    if cabin_params is not None:
        cabin_common = _mapping(
            (spec.get("cabin") or {}).get("common") or {}, "cabin.common")
        geometry["cabin"] = {
            "width": _positive(cabin_params.get("width"), f"cabin.{cabin_variant}.width"),
            "depth": _positive(cabin_params.get("depth"), f"cabin.{cabin_variant}.depth"),
            "height": _positive(cabin_params.get("height"), f"cabin.{cabin_variant}.height"),
            "wall_thickness": _positive(
                cabin_common.get("wall_thickness"), "cabin.common.wall_thickness"),
            "front_offset": _non_negative(
                cabin_params.get("door_offset"), f"cabin.{cabin_variant}.door_offset"),
        }

    return geometry


def _legacy_connected_paths(spec: dict) -> list[str]:
    found: list[str] = []
    door = spec.get("door") or {}
    common = door.get("common") or {}
    for key in ("height", "wall_thickness"):
        if key in common:
            found.append(f"door.common.{key}")
    for variant, keys in {
        "center": ("panel_width",),
        "single_side": ("side_width",),
        "two_side": ("front_width", "rear_width"),
    }.items():
        entry = door.get(variant) or {}
        for key in keys:
            if key in entry:
                found.append(f"door.{variant}.{key}")

    for variant, entry in (spec.get("wall") or {}).items():
        if not isinstance(entry, dict):
            continue
        for key in ("width", "height", "thickness", "opening", "floor"):
            if key in entry:
                found.append(f"wall.{variant}.{key}")

    cabin = spec.get("cabin") or {}
    if "wall_thickness" in (cabin.get("common") or {}):
        found.append("cabin.common.wall_thickness")
    for variant, entry in cabin.items():
        if variant in {"common", "materials", "articulation"} or not isinstance(entry, dict):
            continue
        for key in ("width", "depth", "height", "door_opening", "door_height", "door_offset"):
            if key in entry:
                found.append(f"cabin.{variant}.{key}")

    exterior = spec.get("exterior") or {}
    for key in ("wall_t_half", "wall_top_z", "door_head_z",
                "right_wall_inner_x", "indicator_half_h"):
        if key in exterior:
            found.append(f"exterior.{key}")
    return found


def _canonical_geometry(spec: dict, selection: dict) -> tuple[dict, str]:
    schema_version = spec.get("schema_version")
    geometry = spec.get("geometry")
    if geometry is None:
        return _legacy_geometry(spec, selection), "legacy"
    try:
        parsed_version = int(schema_version)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"schema_version must be {SOURCE_SCHEMA_VERSION} when geometry is present"
        ) from exc
    if parsed_version != SOURCE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version={parsed_version}; expected {SOURCE_SCHEMA_VERSION}")
    duplicates = _legacy_connected_paths(spec)
    if duplicates:
        raise ValueError(
            "schema v2 forbids duplicate connected geometry fields: "
            + ", ".join(sorted(duplicates))
        )
    return copy.deepcopy(_mapping(geometry, "geometry")), "schema_v2"


def _resolve_door_params(spec: dict, door_variant: str | None,
                         doorway: dict, wall_thickness: float) -> dict | None:
    if door_variant is None:
        return None
    catalog = copy.deepcopy(_catalog_entry(spec, "door", door_variant))
    common = copy.deepcopy(_mapping((spec.get("door") or {}).get("common") or {}, "door.common"))
    thickness = _positive(catalog.get("thickness", common.get("thickness")),
                          f"door.{door_variant}.thickness")
    height = doorway["height"]
    width = doorway["width"]
    resolved = {
        **catalog,
        "variant": door_variant,
        "height": height,
        "thickness": thickness,
        "wall_thickness": wall_thickness,
    }
    for key in ("stiffness", "damping", "max_force"):
        if key in common:
            resolved[key] = common[key]

    if door_variant == "center":
        resolved["panel_width"] = width / 2.0
    elif door_variant == "single_side":
        resolved["side_width"] = width
    elif door_variant == "two_side":
        ratios = catalog.get("panel_width_ratios")
        if ratios is None and "front_width" in catalog and "rear_width" in catalog:
            # Strict legacy normalization has already proved that these widths
            # sum to the canonical doorway width.  Convert their shape to the
            # schema-v2 ratio representation instead of requiring a new field
            # in an otherwise valid legacy input.
            front_ratio = _positive(
                catalog["front_width"], "door.two_side.front_width") / width
            rear_ratio = _positive(
                catalog["rear_width"], "door.two_side.rear_width") / width
        else:
            ratios = _mapping(ratios, "door.two_side.panel_width_ratios")
            front_ratio = _positive(ratios.get("front"),
                                    "door.two_side.panel_width_ratios.front")
            rear_ratio = _positive(ratios.get("rear"),
                                   "door.two_side.panel_width_ratios.rear")
        if not math.isclose(front_ratio + rear_ratio, 1.0,
                            rel_tol=0.0, abs_tol=_TOLERANCE):
            raise ValueError(
                "door.two_side.panel_width_ratios must sum to 1, got "
                f"front={front_ratio:.9g}, rear={rear_ratio:.9g}")
        resolved["front_width"] = width * front_ratio
        resolved["rear_width"] = width * rear_ratio
        resolved["panel_gap"] = _non_negative(
            catalog.get("panel_gap", 0.0), "door.two_side.panel_gap")
    else:
        raise ValueError(f"no geometry adapter for door variant {door_variant!r}")
    return resolved


def resolve_elevator_geometry(spec: dict) -> dict:
    """Resolve and validate the selected elevator structural geometry."""
    selection = _mapping(spec.get("selection") or {}, "selection")
    wall_variant = _selected(selection, "wall")
    door_variant = _selected(selection, "door")
    cabin_variant = _selected(selection, "cabin")
    if wall_variant is None and cabin_variant is None:
        raise ValueError("selection.wall and selection.cabin cannot both be skipped")

    geometry, source = _canonical_geometry(spec, selection)
    doorway_cfg = _mapping(geometry.get("doorway"), "geometry.doorway")
    doorway = {
        "width": _positive(doorway_cfg.get("width"), "geometry.doorway.width"),
        "height": _positive(doorway_cfg.get("height"), "geometry.doorway.height"),
    }

    resolved_wall = None
    resolved_floor = None
    wall_thickness = 0.0
    if wall_variant is not None:
        catalog = copy.deepcopy(_catalog_entry(spec, "wall", wall_variant))
        wall_cfg = _mapping(geometry.get("wall"), "geometry.wall")
        floor_cfg = _mapping(geometry.get("hall_floor"), "geometry.hall_floor")
        resolved_wall = {
            **catalog,
            "variant": wall_variant,
            "width": _positive(wall_cfg.get("width"), "geometry.wall.width"),
            "height": _positive(wall_cfg.get("height"), "geometry.wall.height"),
            "thickness": _positive(
                wall_cfg.get("thickness"), "geometry.wall.thickness"),
            "opening": copy.deepcopy(doorway),
        }
        resolved_floor = {
            "width": _positive(floor_cfg.get("width"), "geometry.hall_floor.width"),
            "depth": _positive(floor_cfg.get("depth"), "geometry.hall_floor.depth"),
            "thickness": _positive(
                floor_cfg.get("thickness"), "geometry.hall_floor.thickness"),
        }
        resolved_wall["floor"] = copy.deepcopy(resolved_floor)
        wall_thickness = resolved_wall["thickness"]
        if doorway["width"] >= resolved_wall["width"]:
            raise ValueError(
                f"geometry.doorway.width ({doorway['width']:.6f}) must be smaller "
                f"than geometry.wall.width ({resolved_wall['width']:.6f})")
        if doorway["height"] >= resolved_wall["height"]:
            raise ValueError(
                f"geometry.doorway.height ({doorway['height']:.6f}) must be smaller "
                f"than geometry.wall.height ({resolved_wall['height']:.6f})")

    resolved_cabin = None
    if cabin_variant is not None:
        catalog = copy.deepcopy(_catalog_entry(spec, "cabin", cabin_variant))
        cabin_cfg = _mapping(geometry.get("cabin"), "geometry.cabin")
        resolved_cabin = {
            **catalog,
            "variant": cabin_variant,
            "width": _positive(cabin_cfg.get("width"), "geometry.cabin.width"),
            "depth": _positive(cabin_cfg.get("depth"), "geometry.cabin.depth"),
            "height": _positive(cabin_cfg.get("height"), "geometry.cabin.height"),
            "wall_thickness": _positive(
                cabin_cfg.get("wall_thickness"), "geometry.cabin.wall_thickness"),
            "door_offset": _non_negative(
                cabin_cfg.get("front_offset"), "geometry.cabin.front_offset"),
            "door_opening": doorway["width"],
            "door_height": doorway["height"],
        }
        if doorway["width"] >= resolved_cabin["width"]:
            raise ValueError(
                f"geometry.doorway.width ({doorway['width']:.6f}) must be smaller "
                f"than geometry.cabin.width ({resolved_cabin['width']:.6f})")
        if doorway["height"] >= resolved_cabin["height"]:
            raise ValueError(
                f"geometry.doorway.height ({doorway['height']:.6f}) must be smaller "
                f"than geometry.cabin.height ({resolved_cabin['height']:.6f})")

    if door_variant is not None and cabin_variant is not None:
        expected_cabin = DOOR_CABIN_COMPATIBILITY.get(door_variant)
        if expected_cabin is None:
            raise ValueError(f"unsupported selected door variant {door_variant!r}")
        if cabin_variant != expected_cabin:
            raise ValueError(
                f"selection door/cabin mismatch: door={door_variant!r} requires "
                f"cabin={expected_cabin!r}, got {cabin_variant!r}")

    resolved_door = _resolve_door_params(
        spec, door_variant, doorway, wall_thickness)
    landing_present = bool(
        wall_variant is not None
        and door_variant is not None
        and door_variant in LANDING_DOOR_VARIANTS
    )
    car_present = bool(cabin_variant is not None and door_variant is not None)
    door_thickness = resolved_door["thickness"] if resolved_door is not None else 0.0
    # Ceiling reaches local Y=0; the landing panel rear includes its 1mm offset.
    shaft_clearance = (_positive(cabin_cfg.get("shaft_clearance", 0.005),
                                 "geometry.cabin.shaft_clearance")
                       if resolved_cabin is not None else 0.005)
    epsilon = 0.001
    landing_clearance = (door_thickness + epsilon + shaft_clearance
                         if landing_present else 0.0)
    cabin_root_y = (-(wall_thickness / 2.0 + landing_clearance)
                    if wall_variant is not None else 0.0)
    car_reference_y = wall_thickness / 2.0 if wall_variant is not None else 0.0
    landing_door_y = (
        -(wall_thickness / 2.0 + door_thickness / 2.0 + epsilon)
        if landing_present else None
    )

    hall = None
    if resolved_wall is not None:
        hall = {
            "surface_y": wall_thickness / 2.0,
            "wall_top_z": resolved_wall["height"],
            "door_head_z": doorway["height"],
            "right_door_edge_x": doorway["width"] / 2.0,
        }

    return {
        "version": RESOLVED_GEOMETRY_VERSION,
        "source": source,
        "selection": {
            "wall": wall_variant,
            "door": door_variant,
            "cabin": cabin_variant,
        },
        "doorway": doorway,
        "wall": resolved_wall,
        "hall_floor": resolved_floor,
        "door": resolved_door,
        "cabin": resolved_cabin,
        "hall": hall,
        "assembly": {
            "landing_door_present": landing_present,
            "car_door_present": car_present,
            "wall_thickness": wall_thickness,
            "selected_door_thickness": door_thickness,
            "landing_door_y": landing_door_y,
            "shaft_clearance": shaft_clearance,
            "cabin_root_y": cabin_root_y,
            "car_door_reference_y": car_reference_y,
        },
    }


def resolved_geometry_manifest(resolved: dict) -> dict:
    """Return the runtime-safe, YAML-serializable geometry contract."""
    return copy.deepcopy(resolved)
