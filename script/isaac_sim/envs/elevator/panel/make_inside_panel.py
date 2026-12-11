"""Elevator interior control panel (COP) geometry builder.

Conforms to the elevator pipeline builder contract::

    def build(spec, params, out_path, variant=None) -> Path

The semantic row/grid remains the default layout. ``button_slots`` supplies a
resolved per-key button asset/mounting envelope, and optional ``slot_overrides``
adds small offsets after grid placement. The output is always one
``control_panel.usda`` with slot-sized cutouts and static bezel references.
"""

from __future__ import annotations

import math
import os
from pathlib import Path


def _chunk(items, size):
    return [items[index:index + size] for index in range(0, len(items), size)]


def _key(value) -> str:
    key = str(value)
    if not key or any(not (char.isalnum() or char == '_') for char in key):
        raise ValueError(
            f"control_panel button key {key!r} is incompatible with "
            f"cabin_<key>_btn prim naming")
    return key


def _finite_offset(value, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{location} must be finite, got {value!r}")
    return result


def _normalize_slot_overrides(raw_overrides) -> dict[str, dict[str, float]]:
    if raw_overrides is None:
        return {}
    if not isinstance(raw_overrides, dict):
        raise ValueError(
            f"panel.control_panel.slot_overrides must be a mapping, got "
            f"{type(raw_overrides).__name__}: {raw_overrides!r}")
    result = {}
    for raw_key, raw_value in raw_overrides.items():
        key = _key(raw_key)
        if key in result:
            raise ValueError(
                f"panel.control_panel.slot_overrides contains duplicate key "
                f"after string normalization: {key!r}")
        if not isinstance(raw_value, dict):
            raise ValueError(
                f"panel.control_panel.slot_overrides[{key!r}] must be a "
                f"mapping, got {raw_value!r}")
        unknown = set(raw_value) - {'x_offset', 'z_offset'}
        if unknown:
            raise ValueError(
                f"panel.control_panel.slot_overrides[{key!r}] has unsupported "
                f"keys {sorted(unknown)}; allowed=['x_offset', 'z_offset']")
        result[key] = {
            'x_offset': _finite_offset(
                raw_value.get('x_offset', 0.0),
                f"slot_overrides[{key!r}].x_offset"),
            'z_offset': _finite_offset(
                raw_value.get('z_offset', 0.0),
                f"slot_overrides[{key!r}].z_offset"),
        }
    return result


def resolve_control_panel_layout(params: dict) -> dict:
    """Resolve grid positions, per-key cutouts, panel bounds, and recentering.

    This helper is intentionally free of ``pxr`` imports so geometry contracts
    can be regression-tested with the host Python interpreter.
    """
    columns = int(params['columns'])
    if columns <= 0:
        raise ValueError(f"control_panel.columns must be positive, got {columns}")
    hole_size = float(params['hole_size'])
    hole_sp_x = float(params['hole_spacing_x'])
    hole_sp_z = float(params['hole_spacing_z'])
    gap_bottom = float(params.get('gap_bottom', 0.0))
    gap_top = float(params.get('gap_top', 0.0))
    margin_side = float(params['margin_side'])
    margin_top = float(params['margin_top'])
    margin_bottom = float(params['margin_bottom'])
    dimensions = (
        hole_size, hole_sp_x, hole_sp_z, margin_side, margin_top, margin_bottom,
    )
    if any(value <= 0.0 for value in dimensions):
        raise ValueError(
            f"control_panel layout dimensions must be positive, got "
            f"hole/cell={dimensions}")
    if gap_bottom < 0.0 or gap_top < 0.0:
        raise ValueError("control_panel gap_bottom/gap_top cannot be negative")

    floors = [_key(item) for item in params.get('floors', [])]
    bottom_buttons = [_key(item) for item in params.get('bottom_buttons', [])]
    top_buttons = [_key(item) for item in params.get('top_buttons', [])]

    rows = []
    if bottom_buttons:
        rows.append(('bottom', bottom_buttons))
    for floor_row in _chunk(floors, columns):
        rows.append(('floor', floor_row))
    if top_buttons:
        rows.append(('top', top_buttons))
    if not rows:
        raise ValueError("control_panel has no floor/bottom/top button slots")

    all_keys = [key for _, row_keys in rows for key in row_keys]
    duplicates = sorted({key for key in all_keys if all_keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"control_panel contains duplicate button keys {duplicates}")

    panel_w_cols = max(
        columns,
        len(bottom_buttons) if bottom_buttons else 0,
        len(top_buttons) if top_buttons else 0,
    )
    base_w = margin_side * 2.0 + (panel_w_cols - 1) * hole_sp_x + hole_size
    base_h = (
        margin_bottom + margin_top + hole_size
        + max(0, len(rows) - 1) * hole_sp_z
        + (gap_bottom if bottom_buttons else 0.0)
        + (gap_top if top_buttons else 0.0)
    )

    if columns == 1:
        floor_col_x = [0.0]
    else:
        floor_col_x = [
            -(columns - 1) * hole_sp_x / 2.0 + index * hole_sp_x
            for index in range(columns)
        ]

    def row_x_positions(category, labels):
        if category == 'floor':
            return [floor_col_x[index] for index in range(len(labels))]
        if len(labels) == 1:
            return [0.0]
        return [
            -(len(labels) - 1) * hole_sp_x / 2.0 + index * hole_sp_x
            for index in range(len(labels))
        ]

    base_half_h = base_h / 2.0
    row_z = []
    z_position = -base_half_h + margin_bottom + hole_size / 2.0
    for index, (category, _labels) in enumerate(rows):
        row_z.append(z_position)
        if index + 1 >= len(rows):
            continue
        next_category = rows[index + 1][0]
        step = hole_sp_z
        if category == 'bottom' and next_category == 'floor':
            step += gap_bottom
        elif category == 'floor' and next_category == 'top':
            step += gap_top
        z_position += step

    button_slots = params.get('button_slots')
    legacy_button_usd = params.get('button_usd')
    if button_slots is None:
        button_slots = {
            key: ({'variant': 'legacy', 'usd_path': legacy_button_usd, 'mount': None}
                  if legacy_button_usd else None)
            for key in all_keys
        }
    if not isinstance(button_slots, dict):
        raise ValueError("control_panel button_slots must be a mapping")
    normalized_button_slots = {}
    for raw_key, descriptor in button_slots.items():
        key = _key(raw_key)
        if key in normalized_button_slots:
            raise ValueError(
                f"control_panel button_slots contains duplicate normalized key {key!r}")
        if descriptor is not None and not isinstance(descriptor, dict):
            raise ValueError(
                f"control_panel button_slots[{key!r}] must be a mapping or None")
        normalized_button_slots[key] = descriptor
    missing = set(all_keys) - set(normalized_button_slots)
    extra = set(normalized_button_slots) - set(all_keys)
    if missing or extra:
        raise ValueError(
            f"control_panel button_slots key mismatch: missing={sorted(missing)} "
            f"extra={sorted(extra)}")

    overrides = _normalize_slot_overrides(params.get('slot_overrides'))
    unknown_overrides = set(overrides) - set(all_keys)
    if unknown_overrides:
        raise ValueError(
            f"panel.control_panel.slot_overrides references unknown button keys "
            f"{sorted(unknown_overrides)}")

    slots = []
    for row_index, (category, labels) in enumerate(rows):
        x_positions = row_x_positions(category, labels)
        for label, base_x in zip(labels, x_positions):
            descriptor = normalized_button_slots[label]
            mount = descriptor.get('mount') if descriptor else None
            if mount is not None:
                required = {
                    'body_w', 'body_h', 'inner_w', 'inner_h', 'outer_w', 'outer_h',
                }
                if not isinstance(mount, dict) or required - set(mount):
                    raise ValueError(
                        f"control_panel button_slots[{label!r}].mount is missing "
                        f"{sorted(required - set(mount or {}))}")
                cutout_w = float(mount['inner_w'])
                cutout_h = float(mount['inner_h'])
                outer_w = float(mount['outer_w'])
                outer_h = float(mount['outer_h'])
                if not (float(mount['body_w']) < cutout_w < outer_w
                        and float(mount['body_h']) < cutout_h < outer_h):
                    raise ValueError(
                        f"control_panel slot {label!r}: expected body < cutout "
                        f"< bezel outer, got {mount}")
            else:
                cutout_w = cutout_h = hole_size
                outer_w = outer_h = hole_size
            offset = overrides.get(label, {'x_offset': 0.0, 'z_offset': 0.0})
            slots.append({
                'key': label,
                'category': category,
                'row_index': row_index,
                'x': float(base_x) + offset['x_offset'],
                'z': float(row_z[row_index]) + offset['z_offset'],
                'cutout_w': cutout_w,
                'cutout_h': cutout_h,
                'outer_w': outer_w,
                'outer_h': outer_h,
                'button': descriptor,
            })

    raw_min_x = -base_w / 2.0
    raw_max_x = base_w / 2.0
    raw_min_z = -base_h / 2.0
    raw_max_z = base_h / 2.0
    for slot in slots:
        raw_min_x = min(
            raw_min_x, slot['x'] - slot['outer_w'] / 2.0 - margin_side)
        raw_max_x = max(
            raw_max_x, slot['x'] + slot['outer_w'] / 2.0 + margin_side)
        raw_min_z = min(
            raw_min_z, slot['z'] - slot['outer_h'] / 2.0 - margin_bottom)
        raw_max_z = max(
            raw_max_z, slot['z'] + slot['outer_h'] / 2.0 + margin_top)

    panel_w = raw_max_x - raw_min_x
    panel_h = raw_max_z - raw_min_z
    shift_x = -(raw_min_x + raw_max_x) / 2.0
    shift_z = -(raw_min_z + raw_max_z) / 2.0
    if abs(shift_x) < 1e-12:
        shift_x = 0.0
    if abs(shift_z) < 1e-12:
        shift_z = 0.0
    for slot in slots:
        slot['x'] += shift_x
        slot['z'] += shift_z

    epsilon = 1e-9
    for index, left_slot in enumerate(slots):
        left_outer_bounds = (
            left_slot['x'] - left_slot['outer_w'] / 2.0,
            left_slot['x'] + left_slot['outer_w'] / 2.0,
            left_slot['z'] - left_slot['outer_h'] / 2.0,
            left_slot['z'] + left_slot['outer_h'] / 2.0,
        )
        left_bounds = (
            left_slot['x'] - left_slot['cutout_w'] / 2.0,
            left_slot['x'] + left_slot['cutout_w'] / 2.0,
            left_slot['z'] - left_slot['cutout_h'] / 2.0,
            left_slot['z'] + left_slot['cutout_h'] / 2.0,
        )
        for right_slot in slots[index + 1:]:
            right_outer_bounds = (
                right_slot['x'] - right_slot['outer_w'] / 2.0,
                right_slot['x'] + right_slot['outer_w'] / 2.0,
                right_slot['z'] - right_slot['outer_h'] / 2.0,
                right_slot['z'] + right_slot['outer_h'] / 2.0,
            )
            outer_overlap_x = (
                min(left_outer_bounds[1], right_outer_bounds[1])
                - max(left_outer_bounds[0], right_outer_bounds[0])
            )
            outer_overlap_z = (
                min(left_outer_bounds[3], right_outer_bounds[3])
                - max(left_outer_bounds[2], right_outer_bounds[2])
            )
            if outer_overlap_x > -epsilon and outer_overlap_z > -epsilon:
                raise ValueError(
                    f"control_panel button bezels overlap/touch: "
                    f"{left_slot['key']!r} and {right_slot['key']!r}")

            right_bounds = (
                right_slot['x'] - right_slot['cutout_w'] / 2.0,
                right_slot['x'] + right_slot['cutout_w'] / 2.0,
                right_slot['z'] - right_slot['cutout_h'] / 2.0,
                right_slot['z'] + right_slot['cutout_h'] / 2.0,
            )
            overlap_x = min(left_bounds[1], right_bounds[1]) \
                - max(left_bounds[0], right_bounds[0])
            overlap_z = min(left_bounds[3], right_bounds[3]) \
                - max(left_bounds[2], right_bounds[2])
            if overlap_x > -epsilon and overlap_z > -epsilon:
                raise ValueError(
                    f"control_panel cutouts overlap/touch: "
                    f"{left_slot['key']!r} and {right_slot['key']!r}")

    max_panel_width = params.get('max_panel_width')
    if max_panel_width is not None and panel_w > float(max_panel_width) + epsilon:
        raise ValueError(
            f"control_panel width {panel_w:.4f} m exceeds cabin mount allowance "
            f"{float(max_panel_width):.4f} m "
            f"(columns={columns}, hole_spacing_x={hole_sp_x:.3f}, "
            f"margin_side={margin_side:.3f}, hole_size={hole_size:.3f}; "
            f"reduce columns/hole_spacing_x/margin_side or widen "
            f"geometry.cabin.width relative to geometry.doorway.width)")

    return {
        'width': panel_w,
        'height': panel_h,
        'base_width': base_w,
        'base_height': base_h,
        'origin_shift': (shift_x, shift_z),
        'slots': slots,
    }


def _solid_spans(x_min, x_max, occupied):
    """Return the complement of possibly overlapping occupied X intervals."""
    merged = []
    for left, right in sorted(occupied):
        left = max(x_min, left)
        right = min(x_max, right)
        if right <= left:
            continue
        if merged and left <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    spans = []
    cursor = x_min
    for left, right in merged:
        if left > cursor + 1e-9:
            spans.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < x_max - 1e-9:
        spans.append((cursor, x_max))
    return spans


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layout = resolve_control_panel_layout(params)

    prim_name = params['prim_name']
    panel_w = layout['width']
    panel_h = layout['height']
    panel_depth = float(params['panel_depth'])
    backplate_t = float(params['backplate_t'])
    panel_y = panel_depth / 2.0
    half_w = panel_w / 2.0
    half_h = panel_h / 2.0

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root_path = f'/{prim_name}'
    root = UsdGeom.Xform.Define(stage, root_path)
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'{root_path}/looks')

    material_cfg = params['material']
    material_path = f'{root_path}/looks/panel_material'
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f'{material_path}/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*material_cfg['diffuse']))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(
        material_cfg['roughness'])
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(
        material_cfg['metallic'])
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')

    def make_box(name, width, height, depth, position):
        cube = UsdGeom.Cube.Define(stage, f'{root_path}/{name}')
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
        xform.AddScaleOp().Set(Gf.Vec3f(width, depth, height))
        UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(material)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    # Full backplate remains the press stopper/support behind every cutout.
    make_box('back_plate', panel_w, panel_h, backplate_t,
             (0.0, backplate_t / 2.0, 0.0))

    cutouts = []
    z_edges = {-half_h, half_h}
    for slot in layout['slots']:
        left = slot['x'] - slot['cutout_w'] / 2.0
        right = slot['x'] + slot['cutout_w'] / 2.0
        bottom = slot['z'] - slot['cutout_h'] / 2.0
        top = slot['z'] + slot['cutout_h'] / 2.0
        cutouts.append((left, right, bottom, top))
        z_edges.update((bottom, top))

    # Sweep Z bands and emit the X complement of active cutouts. This authors
    # variable-sized rectangular holes without boolean CSG or a template USD.
    sorted_z = sorted(z_edges)
    for band_index, (z_bottom, z_top) in enumerate(zip(sorted_z, sorted_z[1:])):
        if z_top <= z_bottom + 1e-9:
            continue
        z_mid = (z_bottom + z_top) / 2.0
        active_x = [
            (left, right) for left, right, bottom, top in cutouts
            if bottom < z_mid < top
        ]
        for span_index, (x_left, x_right) in enumerate(
                _solid_spans(-half_w, half_w, active_x)):
            make_box(
                f'tile_{band_index}_{span_index}',
                x_right - x_left,
                z_top - z_bottom,
                panel_depth,
                ((x_left + x_right) / 2.0, panel_y,
                 (z_bottom + z_top) / 2.0),
            )

    common = (spec.get('button') or {}).get('common', {})
    wall_gap = float(common.get('wall_gap', 0.005))
    recess = float(common.get('panel_recess', 0.0))
    button_y = panel_depth - wall_gap - recess
    button_layer_cache = {}

    for slot in layout['slots']:
        descriptor = slot['button']
        if descriptor is None:
            continue
        button_usd = Path(descriptor['usd_path'])
        if button_usd not in button_layer_cache:
            layer = Sdf.Layer.FindOrOpen(str(button_usd))
            if layer is None or not layer.defaultPrim:
                raise ValueError(
                    f"control_panel: button USD has no readable defaultPrim: "
                    f"{button_usd}")
            button_layer_cache[button_usd] = layer.defaultPrim
        button_root = button_layer_cache[button_usd]
        ref_relative = os.path.relpath(str(button_usd), start=str(out_path.parent))
        wrapper_path = f"{root_path}/cabin_{slot['key']}_bezel"
        wrapper = stage.DefinePrim(wrapper_path, 'Xform')
        UsdGeom.Xformable(wrapper).AddTranslateOp().Set(
            Gf.Vec3d(slot['x'], button_y, slot['z']))
        bezel = stage.DefinePrim(f'{wrapper_path}/bezel')
        bezel.GetReferences().AddReference(
            ref_relative, f'/{button_root}/bezel')

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/panel')
    standalone_params = {
        'filename': 'control_panel.usda',
        'prim_name': 'control_panel',
        'panel_depth': 0.025,
        'margin_side': 0.02,
        'margin_top': 0.03,
        'margin_bottom': 0.03,
        'backplate_t': 0.002,
        'hole_size': 0.05,
        'hole_spacing_x': 0.07,
        'hole_spacing_z': 0.07,
        'gap_bottom': 0.07,
        'gap_top': 0.05,
        'columns': 1,
        'floors': ['B2', 'B1', '1', '2', '3', '4', '5', '6', '7'],
        'bottom_buttons': ['open', 'close'],
        'top_buttons': ['emergency'],
        'material': {
            'diffuse': [0.6, 0.6, 0.6],
            'roughness': 0.3,
            'metallic': 1.0,
        },
    }
    output = out_dir / standalone_params['filename']
    build({}, standalone_params, output)
    print(f"Saved control panel to {output}")
    app.close()
