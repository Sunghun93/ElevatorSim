"""Shared hall-lantern validation, color, and USD authoring helpers."""

from __future__ import annotations

import math


SHAPES = frozenset({'rectangle', 'circle'})
LAYOUTS = frozenset({'integrated', 'surface', 'single'})
DIRECTIONS = frozenset({'both', 'up', 'down'})


def positive(params: dict, key: str, location: str) -> float:
    try:
        value = float(params[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{location}.{key} must be a finite number") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"{location}.{key} must be finite and positive, got {value!r}")
    return value


def nonnegative(params: dict, key: str, location: str) -> float:
    try:
        value = float(params[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{location}.{key} must be a finite number") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"{location}.{key} must be finite and non-negative, got {value!r}")
    return value


def validate_contract(params: dict, expected_shape: str,
                      variant: str | None = None) -> tuple[str, str]:
    shape = params.get('shape', expected_shape)
    layout = params.get('layout', variant)
    direction = params.get('direction')
    if shape != expected_shape:
        raise ValueError(
            f"hall lantern builder expected shape={expected_shape!r}, got {shape!r}")
    if layout not in LAYOUTS:
        raise ValueError(
            f"hall lantern layout must be one of {sorted(LAYOUTS)}, got {layout!r}")
    if variant is not None and variant != layout:
        raise ValueError(
            f"hall lantern variant={variant!r} disagrees with layout={layout!r}")
    if direction not in DIRECTIONS:
        raise ValueError(
            f"hall lantern direction must be one of {sorted(DIRECTIONS)}, "
            f"got {direction!r}")
    if layout in {'integrated', 'surface'} and direction != 'both':
        raise ValueError(f"layout={layout!r} requires direction='both'")
    if layout == 'single' and direction == 'both':
        raise ValueError("layout='single' requires direction='up' or 'down'")
    return layout, direction


def active_directions(direction: str) -> tuple[str, ...]:
    return ('up', 'down') if direction == 'both' else (direction,)


def backplate_thickness(spec: dict) -> float:
    common = (spec.get('hall_lantern') or {}).get('common') or {}
    return positive(common, 'backplate_thickness', 'hall_lantern.common')


def on_color(spec: dict, direction: str) -> tuple[float, float, float]:
    hall_lantern = spec.get('hall_lantern') or {}
    common = hall_lantern.get('common') or {}
    options = hall_lantern.get('color_options') or {}
    selected = (spec.get('selection') or {}).get('hall_lantern_color') or {}
    if not isinstance(selected, dict):
        raise ValueError("selection.hall_lantern_color must be an up/down mapping")
    key = selected.get(direction, common.get(f'default_{direction}_color'))
    if key not in options:
        raise ValueError(
            f"hall lantern {direction} color {key!r} is not present in "
            f"hall_lantern.color_options")
    value = options[key]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(
            f"hall_lantern.color_options.{key} must contain three RGB values")
    color = tuple(float(channel) for channel in value)
    if any(not math.isfinite(channel) or channel < 0.0 for channel in color):
        raise ValueError(
            f"hall_lantern.color_options.{key} must contain finite, "
            f"non-negative RGB values")
    return color


def create_preview_material(stage, path: str, *, diffuse, roughness: float,
                            metallic: float, emissive=None):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f'{path}/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*diffuse))
    if emissive is not None:
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*emissive))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(metallic))
    material.CreateSurfaceOutput().ConnectToSource(
        shader.ConnectableAPI(), 'surface')
    return material


def create_structure_material(stage, layout: str):
    if layout == 'surface':
        return create_preview_material(
            stage,
            '/hall_lantern/looks/back_plate_material',
            diffuse=(0.15, 0.15, 0.15),
            roughness=0.4,
            metallic=0.8,
        )
    return create_preview_material(
        stage,
        '/hall_lantern/looks/frame_material',
        diffuse=(0.6, 0.6, 0.6),
        roughness=0.3,
        metallic=1.0,
    )


def create_lens_material(stage, direction: str):
    return create_preview_material(
        stage,
        f'/hall_lantern/looks/{direction}_lens_material',
        diffuse=(0.85, 0.85, 0.85),
        emissive=(0.0, 0.0, 0.0),
        roughness=0.9,
        metallic=0.0,
    )


def create_box(stage, path: str, *, translate, scale, material):
    from pxr import Gf, UsdGeom, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    xform.AddScaleOp().Set(Gf.Vec3d(*scale))
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(material)
    return cube


def author_on_color(prim, spec: dict, direction: str) -> None:
    from pxr import Gf, Sdf

    prim.CreateAttribute('lantern:onColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*on_color(spec, direction)))
