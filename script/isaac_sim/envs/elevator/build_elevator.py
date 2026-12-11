"""Elevator build pipeline entry point.

Usage:
    ./isaaclab.sh -p envs/elevator/build_elevator.py             # default: ./elevator.yaml
    ./isaaclab.sh -p envs/elevator/build_elevator.py --spec PATH # ad-hoc: arbitrary yaml
    ./isaaclab.sh -p envs/elevator/build_elevator.py --gui       # live USD editor

Reads the spec yaml (default: elevator.yaml next to this script) and produces a
self-contained USD set under `output_root/`. The yaml's `output_root` is the
output directory itself (caller-specified, end-to-end path) and `name` is the
top-level USD filename (without extension). The yaml's `building` section carries
the floor list (`floors`) and the build floor (`build_floor`). USD stage units
(meters) and up axis (Z) are fixed by the builders, not the yaml.

Build order:
    1. Wall, button, indicator, hall_lantern, door  (leaf builders)
    2. Cabin components                              (multi-instance leaf)
    3. Panel.call_panel + panel.control_panel        (composite, no refs yet)
    4. Cabin (assembly: refs control_panel + cabin_components + door)
    5. <name>.usda (top assembly: absorbs assemble_exterior.py layout)

All cross-USD references are written as paths RELATIVE TO the layer file so the
`output_root/` directory can be moved/copied without breaking the asset.

Screen and button leaf builders reverse local facing by 180 degrees around Z
at each mesh center. Assembly placements are unchanged; do not add a second
rotation here (cabin body/bezel are referenced independently).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import math
import os
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

from panel.call_panel_geometry import resolve_call_panel_layout

from geometry_resolver import (
    resolve_elevator_geometry,
    resolved_geometry_manifest,
)

BASE_DIR = Path(__file__).resolve().parent   # .../envs/elevator/

# (component_type, variant) -> path to the make_*.py that produces it.
# cabin_component dispatch keys are (component_type, type_name) since each
# component_type itself selects a different module; the variant chosen within
# that type is passed via params/variant to the builder.
BUILDERS = {
    # ─── singleton variants ───
    ('button', 'circle'):    BASE_DIR / 'button' / 'make_circle_button.py',
    ('button', 'ellipse'):   BASE_DIR / 'button' / 'make_ellipse_button.py',
    ('button', 'rectangle'): BASE_DIR / 'button' / 'make_rectangle_button.py',
    ('button', 'square'):    BASE_DIR / 'button' / 'make_square_button.py',

    ('door', 'center'):      BASE_DIR / 'door' / 'make_center_opening_door.py',
    ('door', 'single_side'): BASE_DIR / 'door' / 'make_single_side_opening_door.py',
    ('door', 'two_side'):    BASE_DIR / 'door' / 'make_two_side_opeining_door.py',

    # landing(hall-side) door — same `door` variant/shape, mirrored to +Y. No
    # separate selection key: built automatically alongside the cabin door for
    # any door variant that has a landing builder registered here (center only
    # for now). Reuses door.common + door.<variant> params.
    ('landing_door', 'center'): BASE_DIR / 'door' / 'make_landing_door.py',

    ('wall', 'basic'):       BASE_DIR / 'wall' / 'make_wall.py',

    ('cabin', 'center'):     BASE_DIR / 'cabin' / 'make_cabin.py',
    ('cabin', 'side'):       BASE_DIR / 'cabin' / 'make_cabin.py',
    ('cabin', 'two_speed'):  BASE_DIR / 'cabin' / 'make_cabin.py',

    ('indicator', 'horizontal'): BASE_DIR / 'indicator' / 'make_indicator.py',
    ('indicator', 'vertical'):   BASE_DIR / 'indicator' / 'make_indicator.py',
    ('indicator', 'square'):     BASE_DIR / 'indicator' / 'make_indicator.py',
    ('indicator', 'lcd_large'):  BASE_DIR / 'indicator' / 'make_indicator.py',

    # ─── cabin_component (component-type → module; variant chosen inside type) ───
    ('cabin_component', 'handrail'):            BASE_DIR / 'cabin_component' / 'make_handrail.py',
    ('cabin_component', 'mirror'):              BASE_DIR / 'cabin_component' / 'make_mirror.py',
    ('cabin_component', 'info_board'):          BASE_DIR / 'cabin_component' / 'make_info_board.py',
    ('cabin_component', 'inside_rect_light'):   BASE_DIR / 'cabin_component' / 'make_rect_light.py',
    ('cabin_component', 'inside_circle_light'): BASE_DIR / 'cabin_component' / 'make_circle_light.py',

    # ─── panel ───
    ('panel', 'call_panel'):    BASE_DIR / 'panel' / 'make_panel.py',
    ('panel', 'control_panel'): BASE_DIR / 'panel' / 'make_inside_panel.py',
}

HALL_LANTERN_BUILDERS = {
    'rectangle': BASE_DIR / 'hall_lantern' / 'make_rectangle_lantern.py',
    'circle': BASE_DIR / 'hall_lantern' / 'make_circle_lantern.py',
}
HALL_LANTERN_SELECTION_KEYS = frozenset({'shape', 'layout', 'direction'})
HALL_LANTERN_SHAPES = frozenset(HALL_LANTERN_BUILDERS)
HALL_LANTERN_LAYOUTS = frozenset({'integrated', 'surface', 'single'})
HALL_LANTERN_DIRECTIONS = frozenset({'both', 'up', 'down'})
HALL_LANTERN_CATALOG_KEYS = {
    ('rectangle', 'integrated'): 'integrated',
    ('rectangle', 'surface'): 'surface',
    ('rectangle', 'single'): 'rect_single',
    ('circle', 'integrated'): 'circle_integrated',
    ('circle', 'surface'): 'circle_surface',
    ('circle', 'single'): 'circle_single',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a self-contained elevator USD set under `output_root/` with <name>.usda as the top file.")
    parser.add_argument("--spec", default=None,
                        help="Path to the spec yaml. Defaults to elevator.yaml next to this script.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true",
                      help="Edit the spec with a live Isaac Sim viewport, then Create to publish.")
    mode.add_argument("--dry-run", action="store_true",
                        help="Print the build plan without invoking SimulationApp.")
    return parser.parse_args()


SKIP_SENTINELS = ('none', 'null', 'off', 'skip')
INDICATOR_SCREENS = ('combined', 'number', 'direction')


def _normalize_screen(screen, entry) -> list:
    """Normalize one entry's `screen` to a deduped, non-empty list of tokens.

    A `screen` is now the SET of information shown on a SINGLE physical
    indicator. Accepts a bare string ('combined') or a list (['number',
    'direction']); a bare string is wrapped to a 1-element list.

    Rules:
      - every token must be one of INDICATOR_SCREENS.
      - 'combined' must appear alone (list length 1) — it already merges
        number + direction, so listing it with others is meaningless.
      - exact duplicate tokens within the entry are dropped with a warning.
    """
    if screen is None:
        raise ValueError(
            f"selection.indicator entry {entry!r} is missing required 'screen'.")
    if isinstance(screen, str):
        screens = [screen]
    elif isinstance(screen, list):
        screens = screen
    else:
        raise ValueError(
            f"selection.indicator 'screen' must be a string or a list of "
            f"strings, got {type(screen).__name__}: {screen!r} on entry {entry!r}")

    out = []
    seen = set()
    for s in screens:
        if not isinstance(s, str) or s not in INDICATOR_SCREENS:
            raise ValueError(
                f"selection.indicator screen must be one of {INDICATOR_SCREENS}, "
                f"got {s!r} on entry {entry!r}")
        if s in seen:
            print(f"[warn] selection.indicator: duplicate screen {s!r} within "
                  f"entry {entry!r} — ignoring extra occurrence.", flush=True)
            continue
        seen.add(s)
        out.append(s)

    if not out:
        raise ValueError(
            f"selection.indicator entry {entry!r} has no valid screen value.")
    if 'combined' in out and len(out) > 1:
        raise ValueError(
            f"selection.indicator entry {entry!r}: 'combined' must be the only "
            f"screen value — it already covers both number and direction. Use "
            f"either `screen: combined` (alone) or `screen: [number, direction]`.")
    return out


def _normalize_indicator_side(value) -> list:
    """Normalize one side (hall or cabin) of selection.indicator to a list of
    {type, screen} dicts where `screen` is a non-empty list of tokens. Each
    dict is ONE physical indicator instance. Empty list == skip.

    Accepts:
      - list of dicts `[{type: vertical, screen: [number, direction]}, ...]`
      - single dict `{type: vertical, screen: combined}` -> wrapped in list
      - None / 'none' / 'null' / '~' / [] -> skip
    Each entry's `screen` is normalized/validated by _normalize_screen.
    """
    if value is None:
        return []
    if isinstance(value, str):
        if value.lower() in SKIP_SENTINELS:
            return []
        raise ValueError(
            f"selection.indicator entry '{value}' must be a dict with 'type' "
            f"and 'screen' keys (e.g. {{type: vertical, screen: combined}}), "
            f"not a bare string.")
    if isinstance(value, dict):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []

    raw = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, str) and item.lower() in SKIP_SENTINELS:
            continue
        if not isinstance(item, dict):
            raise ValueError(
                f"selection.indicator entry must be a dict with 'type'/'screen' "
                f"keys, got {type(item).__name__}: {item!r}")
        t = item.get('type')
        if not t or t in SKIP_SENTINELS:
            continue
        screens = _normalize_screen(item.get('screen'), item)
        raw.append({'type': t, 'screen': screens})

    # Drop exact (type, screen-set) duplicates with a warning so human-error in
    # yaml doesn't produce stacked duplicate references at the same position.
    seen = set()
    out = []
    for item in raw:
        key = (item['type'], frozenset(item['screen']))
        if key in seen:
            print(f"[warn] selection.indicator: duplicate entry "
                  f"{{type: {item['type']}, screen: {item['screen']}}} "
                  f"detected on the same side — ignoring extra occurrence.",
                  flush=True)
            continue
        seen.add(key)
        out.append(item)

    return out


def parse_indicator_sel(ind_sel) -> tuple:
    """Return (hall_entries, cabin_entries) as two lists of {type, screen}
    dicts, where `screen` is the (possibly multi-token) list of displays that
    live on ONE physical indicator frame.

    A `screen: [number, direction]` entry is ONE indicator whose frame hosts a
    `number` plane + a `direction` plane (the builder splits the frame's display
    area). It is NOT expanded into two separate indicators — that produced two
    physical frames, which is not the intent. `combined` is one merged plane.

    Accepts only the nested form `{hall: ..., cabin: ...}`. Each side may be
    a list of dicts, a single dict, or a skip sentinel.
    """
    if isinstance(ind_sel, dict) and ('hall' in ind_sel or 'cabin' in ind_sel):
        return (_normalize_indicator_side(ind_sel.get('hall')),
                _normalize_indicator_side(ind_sel.get('cabin')))
    # Top-level skip
    if ind_sel is None or (isinstance(ind_sel, str)
                           and ind_sel.lower() in SKIP_SENTINELS):
        return [], []
    raise ValueError(
        f"selection.indicator must be a dict with 'hall' and/or 'cabin' keys, "
        f"got {type(ind_sel).__name__}: {ind_sel!r}")


def is_skip(value) -> bool:
    """True if `value` signals 'do not build this component'.

    Accepts both yaml-native null (-> None) and the legacy string sentinels
    'none' / 'null' / 'off' / 'skip' (case-insensitive). Missing keys
    (`spec['selection'].get('indicator')` returning None) are also treated as
    skip.
    """
    if value is None:
        return True
    if isinstance(value, str) and value.lower() in ('none', 'null', 'off', 'skip'):
        return True
    return False


def _validate_hall_lantern_colors(spec: dict) -> dict[str, str]:
    """Validate the optional direction-to-color mapping without shaping geometry."""
    selection = spec.get('selection') or {}
    raw = selection.get('hall_lantern_color')
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"selection.hall_lantern_color must be an up/down mapping, got "
            f"{type(raw).__name__}: {raw!r}")
    unknown = set(raw) - {'up', 'down'}
    if unknown:
        raise ValueError(
            f"selection.hall_lantern_color has unsupported keys "
            f"{sorted(map(str, unknown))}; allowed=['down', 'up']")
    options = (spec.get('hall_lantern') or {}).get('color_options') or {}
    if not isinstance(options, dict):
        raise ValueError("hall_lantern.color_options must be a mapping")
    colors: dict[str, str] = {}
    for direction, color_key in raw.items():
        if not isinstance(color_key, str) or color_key not in options:
            raise ValueError(
                f"selection.hall_lantern_color.{direction} references unknown "
                f"color {color_key!r}; available={sorted(map(str, options))}")
        colors[direction] = color_key
    return colors


def parse_hall_lantern_sel(spec: dict, lantern_sel=None) -> dict | None:
    """Normalize a hall-lantern selector to shape/layout/direction/catalog_key.

    The new mapping is authoritative. Legacy scalar dual layouts remain
    unambiguous; legacy single layouts are accepted only when exactly one
    direction is explicitly present in ``hall_lantern_color``.
    """
    if lantern_sel is None:
        lantern_sel = (spec.get('selection') or {}).get('hall_lantern')
    if is_skip(lantern_sel):
        return None

    colors = _validate_hall_lantern_colors(spec)
    if isinstance(lantern_sel, str):
        legacy = {
            'integrated': ('rectangle', 'integrated', 'both'),
            'surface': ('rectangle', 'surface', 'both'),
        }
        if lantern_sel in legacy:
            shape, layout, direction = legacy[lantern_sel]
        elif lantern_sel in {'rect_single', 'circle_single'}:
            explicit_directions = [d for d in ('up', 'down') if d in colors]
            if len(explicit_directions) != 1:
                raise ValueError(
                    f"legacy selection.hall_lantern={lantern_sel!r} is "
                    f"direction-ambiguous: hall_lantern_color must contain "
                    f"exactly one of up/down. Migrate to "
                    f"{{shape: {'rectangle' if lantern_sel == 'rect_single' else 'circle'}, "
                    f"layout: single, direction: up|down}}")
            shape = 'rectangle' if lantern_sel == 'rect_single' else 'circle'
            layout = 'single'
            direction = explicit_directions[0]
        else:
            raise ValueError(
                f"selection.hall_lantern references unsupported legacy value "
                f"{lantern_sel!r}; use a shape/layout/direction mapping")
        print(
            f"[warn] legacy selection.hall_lantern={lantern_sel!r} normalized "
            f"to shape={shape}, layout={layout}, direction={direction}; "
            f"migrate the yaml to the explicit mapping.", flush=True)
    elif isinstance(lantern_sel, dict):
        unknown = set(lantern_sel) - HALL_LANTERN_SELECTION_KEYS
        missing = HALL_LANTERN_SELECTION_KEYS - set(lantern_sel)
        if unknown or missing:
            details = []
            if missing:
                details.append(f"missing={sorted(missing)}")
            if unknown:
                details.append(f"unsupported={sorted(map(str, unknown))}")
            raise ValueError(
                "selection.hall_lantern requires exactly shape/layout/direction; "
                + ', '.join(details))
        shape = lantern_sel['shape']
        layout = lantern_sel['layout']
        direction = lantern_sel['direction']
    else:
        raise ValueError(
            f"selection.hall_lantern must be a shape/layout/direction mapping, "
            f"a supported legacy string, or null; got "
            f"{type(lantern_sel).__name__}: {lantern_sel!r}")

    if shape not in HALL_LANTERN_SHAPES:
        raise ValueError(
            f"selection.hall_lantern.shape must be one of "
            f"{sorted(HALL_LANTERN_SHAPES)}, got {shape!r}")
    if layout not in HALL_LANTERN_LAYOUTS:
        raise ValueError(
            f"selection.hall_lantern.layout must be one of "
            f"{sorted(HALL_LANTERN_LAYOUTS)}, got {layout!r}")
    if direction not in HALL_LANTERN_DIRECTIONS:
        raise ValueError(
            f"selection.hall_lantern.direction must be one of "
            f"{sorted(HALL_LANTERN_DIRECTIONS)}, got {direction!r}")
    if layout in {'integrated', 'surface'} and direction != 'both':
        raise ValueError(
            f"selection.hall_lantern layout={layout!r} requires "
            f"direction='both', got {direction!r}")
    if layout == 'single' and direction == 'both':
        raise ValueError(
            "selection.hall_lantern layout='single' requires direction='up' "
            "or 'down', not 'both'")

    catalog_key = HALL_LANTERN_CATALOG_KEYS[(shape, layout)]
    catalog = spec.get('hall_lantern') or {}
    params = catalog.get(catalog_key)
    if not isinstance(params, dict):
        raise ValueError(
            f"hall_lantern.{catalog_key} parameters are missing or invalid for "
            f"shape={shape}, layout={layout}")
    if not params.get('filename'):
        raise ValueError(f"hall_lantern.{catalog_key}.filename is required")
    return {
        'shape': shape,
        'layout': layout,
        'direction': direction,
        'catalog_key': catalog_key,
    }


def _finite_dimension(params: dict, key: str, location: str,
                      *, allow_zero: bool = False) -> float:
    try:
        value = float(params[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{location}.{key} must be a finite number") from exc
    lower_ok = value >= 0.0 if allow_zero else value > 0.0
    if not math.isfinite(value) or not lower_ok:
        relation = 'non-negative' if allow_zero else 'positive'
        raise ValueError(
            f"{location}.{key} must be finite and {relation}, got {value!r}")
    return value


def hall_lantern_mount_envelope(spec: dict, selection: dict) -> dict[str, float]:
    """Validate selected geometry and return its true mounting envelope."""
    shape = selection['shape']
    layout = selection['layout']
    catalog_key = selection['catalog_key']
    params = (spec.get('hall_lantern') or {}).get(catalog_key) or {}
    common = (spec.get('hall_lantern') or {}).get('common') or {}
    location = f"hall_lantern.{catalog_key}"
    backplate_t = _finite_dimension(
        common, 'backplate_thickness', 'hall_lantern.common')

    if layout == 'surface':
        width = _finite_dimension(params, 'backplate_w', location)
        height = _finite_dimension(params, 'backplate_h', location)
        lens_depth = _finite_dimension(params, 'lens_depth', location)
        depth = backplate_t + lens_depth
    else:
        width = _finite_dimension(params, 'frame_w', location)
        height = _finite_dimension(params, 'frame_h', location)
        depth = _finite_dimension(params, 'frame_depth', location)
        if depth <= backplate_t:
            raise ValueError(
                f"{location}.frame_depth ({depth:.6f}) must exceed "
                f"backplate_thickness ({backplate_t:.6f})")

    if shape == 'rectangle':
        lens_w = _finite_dimension(params, 'lens_w', location)
        if lens_w >= width:
            raise ValueError(
                f"{location}: lens_w ({lens_w:.6f}) must be smaller than "
                f"outer width ({width:.6f})")
        if layout == 'integrated':
            lens_total_h = _finite_dimension(params, 'lens_total_h', location)
            divider = _finite_dimension(
                params, 'lens_divider', location, allow_zero=True)
            if lens_total_h >= height:
                raise ValueError(
                    f"{location}: lens_total_h ({lens_total_h:.6f}) must be "
                    f"smaller than frame_h ({height:.6f})")
            if divider >= lens_total_h:
                raise ValueError(
                    f"{location}: lens_divider ({divider:.6f}) leaves no "
                    f"positive Up/Down lens height")
        elif layout == 'surface':
            lens_h = _finite_dimension(params, 'lens_h', location)
            gap = _finite_dimension(params, 'lens_gap', location, allow_zero=True)
            required = 2.0 * lens_h + gap
            if required > height:
                raise ValueError(
                    f"{location}: dual lenses require {required:.6f} m but "
                    f"backplate_h is {height:.6f} m")
        else:
            lens_h = _finite_dimension(params, 'lens_h', location)
            if lens_h >= height:
                raise ValueError(
                    f"{location}: lens_h ({lens_h:.6f}) must be smaller than "
                    f"frame_h ({height:.6f})")
    else:
        radius = _finite_dimension(params, 'lens_radius', location)
        diameter = 2.0 * radius
        try:
            segments = int(params.get('lens_segments', 32))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{location}.lens_segments must be an integer") from exc
        if segments < 3:
            raise ValueError(f"{location}.lens_segments must be at least 3")
        if diameter >= width:
            raise ValueError(
                f"{location}: lens diameter ({diameter:.6f}) must be smaller "
                f"than outer width ({width:.6f})")
        if layout in {'integrated', 'surface'}:
            gap = _finite_dimension(params, 'lens_gap', location, allow_zero=True)
            required = 2.0 * diameter + gap
            if required > height:
                raise ValueError(
                    f"{location}: dual circle lenses require {required:.6f} m "
                    f"but outer height is {height:.6f} m")
        elif diameter >= height:
            raise ValueError(
                f"{location}: lens diameter ({diameter:.6f}) must be smaller "
                f"than frame_h ({height:.6f})")

    return {
        'width': width,
        'height': height,
        'depth': depth,
        'half_height': height / 2.0,
    }


def indicator_mount_envelope(spec: dict, variant: str) -> dict[str, float]:
    """Return the selected indicator's true outer frame envelope in meters."""
    catalog = spec.get('indicator') or {}
    params = catalog.get(variant)
    if not isinstance(params, dict):
        raise ValueError(f"indicator.{variant} parameters are missing or invalid")
    units = str(catalog.get('units', 'mm')).lower()
    if units not in {'mm', 'm'}:
        raise ValueError(
            f"indicator.units must be 'mm' or 'm', got {catalog.get('units')!r}")
    scale = 0.001 if units == 'mm' else 1.0
    width = _finite_dimension(params, 'frame_width', f'indicator.{variant}') * scale
    height = _finite_dimension(params, 'frame_height', f'indicator.{variant}') * scale
    depth = _finite_dimension(params, 'frame_depth', f'indicator.{variant}') * scale
    return {
        'width': width,
        'height': height,
        'depth': depth,
        'half_width': width / 2.0,
        'half_height': height / 2.0,
    }


def validate_wall_mount(*, label: str, center_x: float, center_z: float,
                        width: float, height: float, wall_width: float,
                        wall_height: float, top_margin: float = 0.02) -> None:
    """Fail before authoring when a hall-mounted component exceeds the wall."""
    half_w = float(width) / 2.0
    half_h = float(height) / 2.0
    min_x = float(center_x) - half_w
    max_x = float(center_x) + half_w
    min_z = float(center_z) - half_h
    max_z = float(center_z) + half_h
    wall_half_w = float(wall_width) / 2.0
    max_allowed_z = float(wall_height) - float(top_margin)
    if min_x < -wall_half_w or max_x > wall_half_w or min_z < 0.0 or max_z > max_allowed_z:
        raise ValueError(
            f"{label} mount exceeds wall envelope: component "
            f"x=[{min_x:.6f}, {max_x:.6f}] z=[{min_z:.6f}, {max_z:.6f}], "
            f"wall x=[{-wall_half_w:.6f}, {wall_half_w:.6f}] "
            f"z=[0.000000, {max_allowed_z:.6f}] "
            f"(wall_width={float(wall_width):.6f}, "
            f"wall_height={float(wall_height):.6f}, top_margin={float(top_margin):.6f})")


def hall_lantern_placement_z(*, door_head_z: float, clearance: float,
                             last_top_z: float, vertical_gap: float,
                             wall_top_z: float, half_height: float,
                             top_margin: float = 0.02) -> float:
    """Return a non-overlapping center Z or fail when the wall is too short."""
    required_z = max(
        float(door_head_z) + float(clearance) + float(half_height),
        float(last_top_z) + float(vertical_gap) + float(half_height),
    )
    max_z = float(wall_top_z) - float(half_height) - float(top_margin)
    if required_z > max_z + 1e-9:
        raise ValueError(
            f"hall_lantern placement requires center_z={required_z:.6f} m "
            f"but wall permits at most {max_z:.6f} m "
            f"(wall_top_z={float(wall_top_z):.6f}, "
            f"half_height={float(half_height):.6f}, "
            f"top_margin={float(top_margin):.6f})")
    return required_z


BUTTON_SELECTION_KEYS = frozenset({'hall', 'cabin'})
CABIN_BUTTON_SELECTION_KEYS = frozenset({'default', 'overrides'})
BUTTON_KEY_RE = re.compile(r'^\w+$')


def _normalize_button_variant(spec: dict, value, location: str) -> str | None:
    """Validate one button variant name and normalize skip sentinels to None."""
    if is_skip(value):
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"{location} must be a button variant string or null/none, got "
            f"{type(value).__name__}: {value!r}")
    catalog = spec.get('button') or {}
    if value not in catalog or value == 'common':
        choices = sorted(k for k in catalog if k != 'common')
        raise ValueError(
            f"{location} references unknown button variant {value!r}; "
            f"available={choices}")
    if ('button', value) not in BUILDERS:
        raise ValueError(
            f"{location} selects button.{value}, but no builder is registered "
            f"for ('button', {value!r})")
    return value


def _normalize_button_key(raw_key, location: str) -> str:
    if isinstance(raw_key, bool) or not isinstance(raw_key, (str, int)):
        raise ValueError(
            f"{location} key must be a string or integer button key, got "
            f"{type(raw_key).__name__}: {raw_key!r}")
    key = str(raw_key)
    if not BUTTON_KEY_RE.fullmatch(key):
        raise ValueError(
            f"{location} key {key!r} is incompatible with runtime prim naming; "
            f"use only letters, digits, or underscore")
    return key


def parse_button_sel(spec: dict, button_sel=None) -> dict:
    """Normalize legacy and split button selection into one explicit contract.

    Returns ``{'hall', 'cabin_default', 'cabin_overrides'}``, where variant
    values are catalog keys or None. Legacy ``button: square`` applies square
    to both sides. A cabin mapping accepts ``default`` plus per-key overrides.
    """
    if button_sel is None:
        button_sel = (spec.get('selection') or {}).get('button')

    if is_skip(button_sel):
        return {'hall': None, 'cabin_default': None, 'cabin_overrides': {}}

    if isinstance(button_sel, str):
        variant = _normalize_button_variant(spec, button_sel, 'selection.button')
        return {
            'hall': variant,
            'cabin_default': variant,
            'cabin_overrides': {},
        }

    if not isinstance(button_sel, dict):
        raise ValueError(
            f"selection.button must be a variant string, a hall/cabin mapping, "
            f"or null; got {type(button_sel).__name__}: {button_sel!r}")

    unknown = set(button_sel) - BUTTON_SELECTION_KEYS
    if unknown:
        raise ValueError(
            f"selection.button has unsupported keys {sorted(map(str, unknown))}; "
            f"allowed={sorted(BUTTON_SELECTION_KEYS)}")

    hall = _normalize_button_variant(
        spec, button_sel.get('hall'), 'selection.button.hall')
    cabin_sel = button_sel.get('cabin')
    if is_skip(cabin_sel):
        return {'hall': hall, 'cabin_default': None, 'cabin_overrides': {}}
    if isinstance(cabin_sel, str):
        return {
            'hall': hall,
            'cabin_default': _normalize_button_variant(
                spec, cabin_sel, 'selection.button.cabin'),
            'cabin_overrides': {},
        }
    if not isinstance(cabin_sel, dict):
        raise ValueError(
            f"selection.button.cabin must be a variant string, a "
            f"default/overrides mapping, or null; got "
            f"{type(cabin_sel).__name__}: {cabin_sel!r}")

    unknown = set(cabin_sel) - CABIN_BUTTON_SELECTION_KEYS
    if unknown:
        raise ValueError(
            f"selection.button.cabin has unsupported keys "
            f"{sorted(map(str, unknown))}; "
            f"allowed={sorted(CABIN_BUTTON_SELECTION_KEYS)}")
    default = _normalize_button_variant(
        spec, cabin_sel.get('default'), 'selection.button.cabin.default')
    raw_overrides = cabin_sel.get('overrides')
    if raw_overrides is None:
        raw_overrides = {}
    if not isinstance(raw_overrides, dict):
        raise ValueError(
            f"selection.button.cabin.overrides must be a mapping, got "
            f"{type(raw_overrides).__name__}: {raw_overrides!r}")

    overrides: dict[str, str | None] = {}
    for raw_key, value in raw_overrides.items():
        key = _normalize_button_key(
            raw_key, 'selection.button.cabin.overrides')
        if key in overrides:
            raise ValueError(
                f"selection.button.cabin.overrides contains duplicate key "
                f"after string normalization: {key!r}")
        overrides[key] = _normalize_button_variant(
            spec, value, f"selection.button.cabin.overrides[{key!r}]")
    return {
        'hall': hall,
        'cabin_default': default,
        'cabin_overrides': overrides,
    }


def button_mount_envelope(spec: dict, variant: str) -> dict[str, float]:
    """Return normalized X/Z body, bore, and bezel dimensions for a variant."""
    params = (spec.get('button') or {}).get(variant)
    if not isinstance(params, dict):
        raise ValueError(f"button.{variant} parameters are missing or invalid")
    body = params.get('body') or {}
    bezel = params.get('bezel') or {}

    if variant == 'circle':
        body_w = body_h = 2.0 * float(body['radius'])
        inner_w = inner_h = 2.0 * float(bezel['inner_r'])
        outer_w = float(bezel['outer_w'])
        outer_h = float(bezel['outer_h'])
    elif variant == 'ellipse':
        body_w = float(body['width'])
        body_h = float(body['height_z'])
        inner_w = float(bezel['inner_w'])
        inner_h = float(bezel['inner_h'])
        outer_w = float(bezel['outer_w'])
        outer_h = float(bezel['outer_h'])
    elif variant == 'rectangle':
        body_w = float(body['width'])
        body_h = float(body['height'])
        inner_w = float(bezel['inner_w'])
        inner_h = float(bezel['inner_h'])
        outer_size = bezel.get('outer_size')
        raw_outer_w = bezel.get('outer_w', outer_size)
        raw_outer_h = bezel.get('outer_h', outer_size)
        if raw_outer_w is None or raw_outer_h is None:
            raise ValueError(
                f"button.{variant}.bezel requires outer_w/outer_h or the "
                f"legacy outer_size")
        outer_w = float(raw_outer_w)
        outer_h = float(raw_outer_h)
    elif variant == 'square':
        body_w = body_h = float(body['size'])
        inner_w = inner_h = float(bezel['inner_size'])
        outer_w = outer_h = float(bezel['outer_size'])
    else:
        raise ValueError(
            f"button.{variant}: no mounting-envelope adapter is implemented")

    envelope = {
        'body_w': body_w,
        'body_h': body_h,
        'inner_w': inner_w,
        'inner_h': inner_h,
        'outer_w': outer_w,
        'outer_h': outer_h,
    }
    if any(value <= 0.0 for value in envelope.values()):
        raise ValueError(
            f"button.{variant}: mounting dimensions must be positive, got "
            f"{envelope}")
    if not (body_w < inner_w < outer_w and body_h < inner_h < outer_h):
        raise ValueError(
            f"button.{variant}: expected body < bezel inner < bezel outer on "
            f"both X/Z axes, got body=({body_w:.6f}, {body_h:.6f}) "
            f"inner=({inner_w:.6f}, {inner_h:.6f}) "
            f"outer=({outer_w:.6f}, {outer_h:.6f})")
    return envelope


def control_panel_button_keys(spec: dict) -> list[str]:
    """Return the unique cabin button keys in semantic order."""
    panel = (spec.get('panel') or {}).get('control_panel') or {}
    building = spec.get('building') or {}
    floors = building.get('floors') or panel.get('floors') or []
    raw_keys = list(floors) + list(panel.get('bottom_buttons') or []) \
        + list(panel.get('top_buttons') or [])
    keys: list[str] = []
    seen: set[str] = set()
    for raw_key in raw_keys:
        key = _normalize_button_key(raw_key, 'panel.control_panel button')
        if key in seen:
            raise ValueError(
                f"panel.control_panel contains duplicate button key {key!r}")
        seen.add(key)
        keys.append(key)
    return keys


def resolve_cabin_button_variants(spec: dict, button_selection: dict) -> dict[str, str | None]:
    keys = control_panel_button_keys(spec)
    known = set(keys)
    overrides = button_selection['cabin_overrides']
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(
            f"selection.button.cabin.overrides references keys not present in "
            f"building.floors/bottom_buttons/top_buttons: {sorted(unknown)}")
    default = button_selection['cabin_default']
    return {key: overrides.get(key, default) for key in keys}


def load_builder(module_path: Path):
    """Load a make_*.py file as a module and return its build() function."""
    if not module_path.exists():
        raise FileNotFoundError(f"builder module not found: {module_path}")
    # Use a unique module name so loads don't collide.
    mod_name = f"_pipeline_{module_path.stem}_{id(module_path)}"
    spec = importlib.util.spec_from_file_location(mod_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import builder from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build"):
        raise AttributeError(f"{module_path} does not export build()")
    return mod.build


def relpath(target: Path, anchor_dir: Path) -> str:
    return os.path.relpath(str(target), start=str(anchor_dir))


def _canonical_manifest_spec(spec: dict, resolved: dict,
                             generated_files: list[str]) -> dict:
    """Return the schema-v2 runtime manifest without legacy duplicate geometry."""
    manifest = copy.deepcopy(spec)
    manifest['schema_version'] = 2
    panel_shape = parse_call_panel_sel(spec)
    call_panel = (manifest.get('panel') or {}).get('call_panel')
    if isinstance(call_panel, dict):
        # Public shape selection has one source in newly written manifests.
        if manifest.get('selection') is None:
            manifest['selection'] = {}
        manifest['selection'].setdefault('panel', {})['call_panel'] = panel_shape
        call_panel.pop('shape', None)
    geometry: dict = {'doorway': copy.deepcopy(resolved['doorway'])}
    if resolved.get('wall'):
        geometry['wall'] = {
            key: resolved['wall'][key] for key in ('width', 'height', 'thickness')
        }
        geometry['hall_floor'] = copy.deepcopy(resolved['hall_floor'])
    if resolved.get('cabin'):
        geometry['cabin'] = {
            'width': resolved['cabin']['width'],
            'depth': resolved['cabin']['depth'],
            'height': resolved['cabin']['height'],
            'wall_thickness': resolved['cabin']['wall_thickness'],
            'front_offset': resolved['cabin']['door_offset'],
            'shaft_clearance': resolved['assembly']['shaft_clearance'],
        }
    manifest['geometry'] = geometry
    manifest['resolved_geometry'] = resolved_geometry_manifest(resolved)
    manifest['build_manifest'] = {
        'generated_files': list(generated_files),
    }

    door = manifest.get('door') or {}
    for key in ('height', 'wall_thickness'):
        (door.get('common') or {}).pop(key, None)
    for variant, keys in {
        'center': ('panel_width',),
        'single_side': ('side_width',),
        'two_side': ('front_width', 'rear_width'),
    }.items():
        entry = door.get(variant) or {}
        for key in keys:
            entry.pop(key, None)
    # Legacy two-speed specs store two absolute widths.  Once those duplicate
    # doorway dimensions are removed, retain the shape as ratios so the schema
    # v2 resolver can reproduce the exact selected split from geometry.doorway.
    if resolved['selection'].get('door') == 'two_side':
        entry = door.get('two_side') or {}
        if 'panel_width_ratios' not in entry:
            doorway_width = float(resolved['doorway']['width'])
            entry['panel_width_ratios'] = {
                'front': float(resolved['door']['front_width']) / doorway_width,
                'rear': float(resolved['door']['rear_width']) / doorway_width,
            }

    for entry in (manifest.get('wall') or {}).values():
        if not isinstance(entry, dict):
            continue
        for key in ('width', 'height', 'thickness', 'opening', 'floor'):
            entry.pop(key, None)

    cabin = manifest.get('cabin') or {}
    (cabin.get('common') or {}).pop('wall_thickness', None)
    for variant, entry in cabin.items():
        if variant in {'common', 'materials', 'articulation'} or not isinstance(entry, dict):
            continue
        for key in ('width', 'depth', 'height', 'door_opening',
                    'door_height', 'door_offset'):
            entry.pop(key, None)
    if cabin.get('common') == {}:
        cabin.pop('common', None)

    exterior = manifest.get('exterior') or {}
    for key in ('wall_t_half', 'wall_top_z', 'door_head_z',
                'right_wall_inner_x', 'indicator_half_h'):
        exterior.pop(key, None)
    # build_floor/floors are injected into the mutable build copy for legacy
    # builders.  The output manifest keeps building.* as their sole source.
    manifest.pop('floor', None)
    ((manifest.get('panel') or {}).get('control_panel') or {}).pop('floors', None)
    return manifest


def _write_yaml_atomic(path: Path, data: dict) -> None:
    """Write YAML through a sibling temporary file, then atomically replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    os.close(file_descriptor)
    temp_path = Path(temp_name)
    try:
        with open(temp_path, 'w', encoding='utf-8') as file_handle:
            yaml.safe_dump(data, file_handle, sort_keys=False, allow_unicode=True)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def publish_staged_build(staging_dir: Path, target_dir: Path) -> None:
    """Publish a successful staged build without replacing unmanaged assets.

    Each file is replaced atomically. Existing generated files are moved to a
    temporary rollback tree until every staged file (manifest last) succeeds.
    """
    staging_dir = staging_dir.resolve()
    target_dir = target_dir.resolve()
    if staging_dir == target_dir or target_dir in staging_dir.parents:
        raise ValueError(
            f"staging and target must be separate sibling trees: "
            f"staging={staging_dir}, target={target_dir}")
    files = sorted(
        (path for path in staging_dir.rglob('*') if path.is_file()),
        key=lambda path: (path.name.endswith('_spec.yaml'), str(path.relative_to(staging_dir))),
    )
    staged_manifests = [path for path in files if path.name.endswith('_spec.yaml')]
    if len(staged_manifests) != 1:
        raise ValueError(
            f"staging must contain exactly one '*_spec.yaml', found "
            f"{[path.name for path in staged_manifests]}")
    target_dir.mkdir(parents=True, exist_ok=True)
    target_manifests = sorted(target_dir.glob('*_spec.yaml'))
    if len(target_manifests) > 1:
        raise ValueError(
            f"target contains multiple active manifests: "
            f"{[path.name for path in target_manifests]}")
    staged_relatives = {path.relative_to(staging_dir) for path in files}
    stale_managed: set[Path] = set()
    if target_manifests:
        old_manifest = target_manifests[0]
        stale_managed.add(old_manifest.relative_to(target_dir))
        try:
            with open(old_manifest, encoding='utf-8') as file_handle:
                old_data = yaml.safe_load(file_handle) or {}
            generated = ((old_data.get('build_manifest') or {})
                         .get('generated_files') or []) if isinstance(old_data, dict) else []
            for raw_relative in generated:
                relative = Path(str(raw_relative))
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError(
                        f"old manifest contains unsafe generated path: {raw_relative!r}")
                stale_managed.add(relative)
        except yaml.YAMLError as exc:
            raise ValueError(f"cannot parse old target manifest {old_manifest}: {exc}") from exc
    stale_managed.difference_update(staged_relatives)
    rollback_dir = Path(tempfile.mkdtemp(
        prefix=f'.{target_dir.name}.rollback-', dir=str(target_dir.parent)))
    installed: list[Path] = []
    backed_up: list[tuple[Path, Path]] = []
    try:
        # Remove only files explicitly owned by the previous build manifest.
        # Unmanaged photos, notes, and hand-authored assets remain untouched.
        for relative in sorted(stale_managed, key=str):
            destination = target_dir / relative
            if not destination.is_file():
                continue
            backup = rollback_dir / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            os.replace(destination, backup)
            backed_up.append((destination, backup))
        for source in files:
            relative = source.relative_to(staging_dir)
            destination = target_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                backup = rollback_dir / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.replace(destination, backup)
                backed_up.append((destination, backup))
            file_descriptor, temp_name = tempfile.mkstemp(
                prefix=f'.{destination.name}.', suffix='.publish',
                dir=str(destination.parent))
            os.close(file_descriptor)
            temp_destination = Path(temp_name)
            try:
                shutil.copy2(source, temp_destination)
                os.replace(temp_destination, destination)
            finally:
                if temp_destination.exists():
                    temp_destination.unlink()
            installed.append(destination)
    except Exception:
        for destination in reversed(installed):
            if destination.exists():
                destination.unlink()
        for destination, backup in reversed(backed_up):
            if backup.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, destination)
        raise
    finally:
        shutil.rmtree(rollback_dir, ignore_errors=True)


def validate_staged_build(spec: dict, resolved: dict, staging_dir: Path,
                          leafs: dict, cabin_out: Path | None,
                          top_path: Path, library_paths: list[Path]) -> None:
    """Open generated stages and verify their authored geometry before publish.

    Formula validation catches configuration mistakes before USD authoring.  This
    second gate measures the actual authored Cube AABBs and assembly transforms,
    so a builder regression cannot be blessed by a truthful-looking manifest.
    """
    from pxr import Usd, UsdGeom

    tolerance = 1.0e-6

    def close(actual, expected, label):
        if not math.isclose(float(actual), float(expected), rel_tol=0.0,
                            abs_tol=tolerance):
            raise ValueError(
                f"staged USD validation failed for {label}: "
                f"actual={float(actual):.9g} expected={float(expected):.9g}")

    def open_stage(path: Path):
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError(f"cannot open generated USD: {path}")
        if not stage.GetDefaultPrim().IsValid():
            raise ValueError(f"generated USD has no valid defaultPrim: {path}")
        return stage

    def cube_range(stage, name: str):
        matches = [prim for prim in stage.Traverse()
                   if prim.GetName() == name and prim.IsA(UsdGeom.Cube)]
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one Cube {name!r} in "
                f"{stage.GetRootLayer().realPath}, found {len(matches)}")
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
        return cache.ComputeWorldBound(matches[0]).ComputeAlignedRange()

    def size(bounds, axis: int) -> float:
        return float(bounds.GetMax()[axis] - bounds.GetMin()[axis])

    def center(bounds, axis: int) -> float:
        return float((bounds.GetMax()[axis] + bounds.GetMin()[axis]) / 2.0)

    # Every generated layer must parse and identify a default prim.  The list is
    # collected before the manifest is written, so no stale/partial result can
    # become the runtime contract.
    generated_paths = [path for path in staging_dir.rglob('*') if path.is_file()]
    for path in generated_paths:
        if path.suffix.lower() in {'.usd', '.usda', '.usdc'}:
            open_stage(path)

    if leafs.get('wall'):
        stage = open_stage(leafs['wall'])
        left = cube_range(stage, 'left_wall')
        right = cube_range(stage, 'right_wall')
        top = cube_range(stage, 'top_wall')
        floor = cube_range(stage, 'floor')
        close(right.GetMin()[0] - left.GetMax()[0],
              resolved['doorway']['width'], 'wall doorway width')
        close(min(left.GetMax()[2], right.GetMax()[2]),
              resolved['doorway']['height'], 'wall doorway height')
        close(size(top, 0), resolved['wall']['width'], 'wall width')
        close(max(left.GetMax()[2], right.GetMax()[2], top.GetMax()[2]),
              resolved['wall']['height'], 'wall height')
        close(size(left, 1), resolved['wall']['thickness'], 'wall thickness')
        close(size(floor, 0), resolved['hall_floor']['width'], 'hall floor width')
        close(size(floor, 1), resolved['hall_floor']['depth'], 'hall floor depth')
        close(size(floor, 2), resolved['hall_floor']['thickness'],
              'hall floor thickness')

    if leafs.get('door'):
        stage = open_stage(leafs['door'])
        door_variant = resolved['selection']['door']
        names = (['cabin_single_door'] if door_variant == 'single_side'
                 else ['cabin_left_door', 'cabin_right_door'])
        panels = [cube_range(stage, name) for name in names]
        close(sum(size(panel, 0) for panel in panels),
              resolved['doorway']['width'], 'car door span')
        for index, panel in enumerate(panels):
            close(size(panel, 2), resolved['doorway']['height'],
                  f'car door panel[{index}] height')
            close(size(panel, 1), resolved['door']['thickness'],
                  f'car door panel[{index}] thickness')

    if leafs.get('landing_door'):
        stage = open_stage(leafs['landing_door'])
        for name in ('landing_left_door', 'landing_right_door'):
            panel = cube_range(stage, name)
            close(center(panel, 1), resolved['assembly']['landing_door_y'],
                  f'{name} Y')

    if cabin_out is not None:
        stage = open_stage(cabin_out)
        left = cube_range(stage, 'left_wall')
        right = cube_range(stage, 'right_wall')
        front_left = cube_range(stage, 'front_left')
        front_right = cube_range(stage, 'front_right')
        front_top = cube_range(stage, 'front_top')
        wall_t = resolved['cabin']['wall_thickness']
        close(right.GetMin()[0] - left.GetMax()[0],
              resolved['cabin']['width'], 'cabin interior width')
        close(size(left, 1), resolved['cabin']['depth'], 'cabin depth')
        close(size(left, 2), resolved['cabin']['height'], 'cabin height')
        close(size(left, 0), wall_t, 'cabin wall thickness')
        close(front_right.GetMin()[0] - front_left.GetMax()[0],
              resolved['doorway']['width'], 'cabin doorway width')
        close(front_top.GetMin()[2], resolved['doorway']['height'],
              'cabin doorway height')
        close(-center(front_left, 1) - wall_t / 2.0,
              resolved['cabin']['door_offset'], 'cabin front offset')

    top_stage = open_stage(top_path)
    cabin_prim = top_stage.GetPrimAtPath('/World/cabin')
    if cabin_out is not None:
        if not cabin_prim.IsValid():
            raise ValueError("top assembly is missing /World/cabin")
        transform = UsdGeom.Xformable(cabin_prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        close(transform.ExtractTranslation()[1],
              resolved['assembly']['cabin_root_y'], 'top assembly cabin root Y')
    if leafs.get('wall') and not top_stage.GetPrimAtPath('/World/wall').IsValid():
        raise ValueError("top assembly is missing /World/wall")
    if leafs.get('landing_door') and not top_stage.GetPrimAtPath(
            '/World/landing_door').IsValid():
        raise ValueError("top assembly is missing /World/landing_door")

    if cabin_out is not None and resolved['assembly']['landing_door_present']:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        landing = top_stage.GetPrimAtPath('/World/landing_door')
        rear = cache.ComputeWorldBound(landing).ComputeAlignedRange().GetMin()[1]
        required = resolved['assembly']['shaft_clearance']
        for suffix in ('cabin_frame/ceiling', 'door'):
            moving = top_stage.GetPrimAtPath('/World/cabin/' + suffix)
            if moving:
                front = cache.ComputeWorldBound(moving).ComputeAlignedRange().GetMax()[1]
                if rear - front < required - 1e-6:
                    raise ValueError(f'{suffix}: shaft clearance {rear-front:.6f} m '
                                     f'is below {required:.6f} m')

    for library_path in library_paths:
        stage = open_stage(library_path)
        if library_path.name == 'hall_exterior.usda':
            if not stage.GetPrimAtPath('/hall_exterior/wall').IsValid():
                raise ValueError("hall_exterior.usda is missing /hall_exterior/wall")
            if resolved['assembly']['landing_door_present'] and not stage.GetPrimAtPath(
                    '/hall_exterior/landing_door').IsValid():
                raise ValueError(
                    "hall_exterior.usda is missing /hall_exterior/landing_door")


def add_reference(stage, prim_path: str, ref_target: Path, anchor_dir: Path,
                  translate=(0.0, 0.0, 0.0), rotate_z_deg: float | None = None):
    """Define an Xform prim and add a layer-relative reference."""
    from pxr import UsdGeom, Gf
    prim = stage.DefinePrim(prim_path, 'Xform')
    prim.GetReferences().AddReference(relpath(ref_target, anchor_dir))
    xf = UsdGeom.Xformable(prim)
    xf.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if rotate_z_deg:
        xf.AddRotateZOp().Set(float(rotate_z_deg))
    return prim


def build_leafs(spec: dict, ev_dir: Path, resolved: dict | None = None) -> dict:
    """Build all leaf USDs (no cross-USD refs). Returns dict of produced paths."""
    sel = spec['selection']
    out: dict = {'cabin_components': []}

    # wall (optional)
    wall_variant = sel.get('wall')
    if not is_skip(wall_variant):
        wall_params = (dict(resolved['wall']) if resolved is not None
                       else dict(spec['wall'][wall_variant]))
        out['wall'] = ev_dir / 'wall' / wall_params['filename']
        load_builder(BUILDERS[('wall', wall_variant)])(spec, wall_params, out['wall'],
                                                        variant=wall_variant)
    else:
        out['wall'] = None

    # button (optional, hall/cabin split + cabin per-key overrides). Build each
    # selected shape once, then share its path across every matching slot.
    button_selection = parse_button_sel(spec, sel.get('button'))
    wall_enabled = not is_skip(sel.get('wall'))
    cabin_enabled = not is_skip(sel.get('cabin'))
    cabin_variants = (
        resolve_cabin_button_variants(spec, button_selection)
        if cabin_enabled else {}
    )
    required_variants = {
        variant for variant in [
            button_selection['hall'] if wall_enabled else None,
            *cabin_variants.values(),
        ] if variant is not None
    }
    built_buttons: dict[str, Path] = {}
    filename_owner: dict[str, str] = {}
    for btn_variant in sorted(required_variants):
        btn_params = spec['button'][btn_variant]
        filename = str(btn_params['filename'])
        previous = filename_owner.get(filename)
        if previous is not None and previous != btn_variant:
            raise ValueError(
                f"button variants {previous!r} and {btn_variant!r} both write "
                f"button/{filename}; filenames must be unique")
        filename_owner[filename] = btn_variant
        button_mount_envelope(spec, btn_variant)  # validate before authoring USD
        usd_path = ev_dir / 'button' / filename
        load_builder(BUILDERS[('button', btn_variant)])(
            spec, btn_params, usd_path, variant=btn_variant)
        built_buttons[btn_variant] = usd_path

    hall_variant = button_selection['hall'] if wall_enabled else None
    out['button_hall'] = built_buttons.get(hall_variant)
    out['button_hall_mount'] = (
        button_mount_envelope(spec, hall_variant) if hall_variant else None)
    cabin_default = button_selection['cabin_default'] if cabin_enabled else None
    out['button_cabin_default'] = built_buttons.get(cabin_default)
    out['button_cabin_by_key'] = {}
    for key, btn_variant in cabin_variants.items():
        if btn_variant is None:
            out['button_cabin_by_key'][key] = None
            continue
        out['button_cabin_by_key'][key] = {
            'variant': btn_variant,
            'usd_path': built_buttons[btn_variant],
            'mount': button_mount_envelope(spec, btn_variant),
        }

    # indicator: each side is a list of {type, screen} entries, where `screen`
    # is an ordered token list. One physical indicator (one frame) is built per
    # distinct (type, screen-tokens) layout — the builder splits the frame's
    # display area into one plane per token (e.g. number + direction -> two
    # screens inside the same frame). The USD is keyed/filenamed by the token
    # tuple so different layouts don't collide and identical ones are shared.
    hall_entries, cabin_entries = parse_indicator_sel(sel.get('indicator'))
    built_ind: dict = {}   # (type, tuple(screens)) -> out_path
    for entry in hall_entries + cabin_entries:
        t = entry['type']
        key = (t, tuple(entry['screen']))
        if key in built_ind:
            continue
        ind_params = dict(spec['indicator'][t])
        base = ind_params.get('output_file') or ind_params.get('filename')
        stem, dot, ext = base.rpartition('.')
        token_suffix = '_'.join(entry['screen'])   # e.g. 'combined' or 'number_direction'
        ind_filename = f"{stem}_{token_suffix}.{ext}" if dot else f"{base}_{token_suffix}"
        usd_path = ev_dir / 'indicator' / ind_filename
        ind_params['screens'] = list(entry['screen'])
        load_builder(BUILDERS[('indicator', t)])(spec, ind_params, usd_path, variant=t)
        built_ind[key] = usd_path
    # Store as list[(entry_dict, usd_path)] preserving yaml order so the
    # top assembly / cabin assembly can place + name each instance.
    out['indicator_hall']  = [(e, built_ind[(e['type'], tuple(e['screen']))]) for e in hall_entries]
    out['indicator_cabin'] = [(e, built_ind[(e['type'], tuple(e['screen']))]) for e in cabin_entries]

    # hall_lantern (optional). Geometry is selected only by the explicit
    # shape/layout/direction contract; color keys never decide lens count.
    lan_selection = parse_hall_lantern_sel(spec, sel.get('hall_lantern'))
    if lan_selection is not None:
        catalog_key = lan_selection['catalog_key']
        lan_params = dict(spec['hall_lantern'][catalog_key])
        lan_params.update({
            'shape': lan_selection['shape'],
            'layout': lan_selection['layout'],
            'direction': lan_selection['direction'],
        })
        out['hall_lantern'] = (
            ev_dir / 'hall_lantern' / lan_params['filename'])
        out['hall_lantern_selection'] = lan_selection
        out['hall_lantern_mount'] = hall_lantern_mount_envelope(
            spec, lan_selection)
        load_builder(HALL_LANTERN_BUILDERS[lan_selection['shape']])(
            spec, lan_params, out['hall_lantern'],
            variant=lan_selection['layout'])
    else:
        out['hall_lantern'] = None
        out['hall_lantern_selection'] = None
        out['hall_lantern_mount'] = None

    # door (optional). When a cabin door is built, also build the matching
    # landing(hall-side) door from the SAME `door` variant/params — there is no
    # separate yaml section: the landing door has identical shape/behaviour, just
    # mirrored to the hall side (+Y). Only filename/prim_name differ so the leaf
    # doesn't collide with the cabin door USD. Variants without a landing builder
    # registered leave landing_door = None.
    door_variant = sel.get('door')
    if not is_skip(door_variant):
        if resolved is None:
            raise ValueError("build_leafs requires resolved geometry when door is enabled")
        door_params = dict(resolved['door'])
        if resolved['assembly']['car_door_present']:
            out['door'] = ev_dir / 'door' / door_params['filename']
            load_builder(BUILDERS[('door', door_variant)])(
                spec, door_params, out['door'], variant=door_variant)
        else:
            out['door'] = None
        landing_builder_key = ('landing_door', door_variant)
        if (resolved['assembly']['landing_door_present']
                and landing_builder_key in BUILDERS):
            landing_params = dict(door_params)
            landing_params['filename'] = f'landing_{door_variant}_door.usda'
            landing_params['prim_name'] = f'landing_{door_variant}_door'
            out['landing_door'] = ev_dir / 'door' / landing_params['filename']
            load_builder(BUILDERS[landing_builder_key])(spec, landing_params,
                                                        out['landing_door'],
                                                        variant=door_variant)
        else:
            out['landing_door'] = None
    else:
        out['door'] = None
        out['landing_door'] = None

    # cabin_components — multi-instance list. Tuple shape (4-tuple) shared by
    # all cabin component entries (cabin_components / control_panel / indicator):
    #   (placement_group, instance_prim_name, placement_key, usd_path)
    # where placement_group selects which PLACEMENT table in make_cabin.py and
    # placement_key indexes within it.
    for cc in sel.get('cabin_components', []):
        comp_type = cc['type']
        comp_variant = cc['variant']
        comp_registry = spec['cabin_component'][comp_type]
        params = {**comp_registry.get('defaults', {}),
                  **comp_registry['variants'][comp_variant]}
        comp_out = ev_dir / 'cabin_component' / params['filename']
        load_builder(BUILDERS[('cabin_component', comp_type)])(spec, params, comp_out,
                                                                variant=comp_variant)
        instance_name = f'{comp_type}_{comp_variant}'
        out['cabin_components'].append(
            (comp_type, instance_name, comp_variant, comp_out))

    return out


def parse_call_panel_sel(spec: dict) -> str:
    """Resolve public selection, accepting an unambiguous legacy shape input.

    Omitted keys default to rectangle. Explicit null/skip is not a shape;
    panel existence remains determined by the selected hall wall.
    """
    selection = spec.get('selection')
    if selection is None:
        selection = {}
    if not isinstance(selection, dict):
        raise ValueError('selection must be a mapping')
    selected = selection.get('panel', {})
    if not isinstance(selected, dict):
        raise ValueError('selection.panel must be a mapping with call_panel')
    unknown = set(selected) - {'call_panel'}
    if unknown:
        raise ValueError(f'selection.panel has unsupported keys: {sorted(map(str, unknown))}')
    catalog = spec.get('panel') or {}
    if not isinstance(catalog, dict):
        raise ValueError('panel must be a mapping')
    params = catalog.get('call_panel') or {}
    if not isinstance(params, dict):
        raise ValueError('panel.call_panel must be a mapping')
    for mapping, key, location in [
        (selected, 'call_panel', 'selection.panel.call_panel'),
        (params, 'shape', 'panel.call_panel.shape (legacy)'),
    ]:
        if key in mapping and mapping[key] not in ('rectangle', 'circle'):
            raise ValueError(f'{location} must be rectangle or circle, got {mapping[key]!r}')
    if ('call_panel' in selected and 'shape' in params
            and selected['call_panel'] != params['shape']):
        raise ValueError('conflicting selection.panel.call_panel and legacy panel.call_panel.shape; '
                         'remove the legacy shape field')
    return selected.get('call_panel', params.get('shape', 'rectangle'))


def call_panel_params(spec: dict) -> dict:
    """One mounting/layout contract for preflight, leaf building and assembly."""
    params = dict(spec['panel']['call_panel'])
    params['shape'] = parse_call_panel_sel(spec)
    variant = parse_button_sel(spec)['hall']
    params['button_variant'] = variant
    if variant:
        params['button_mount'] = button_mount_envelope(spec, variant)
    layout = resolve_call_panel_layout(params)
    if layout['shape'] == 'circle' and variant:
        # Body back face at maximum travel must remain in front of stopper.
        common = (spec.get('button') or {}).get('common', {})
        body = spec['button'][variant]['body']
        bezel = spec['button'][variant]['bezel']
        recess = float(common.get('panel_recess', 0))
        travel = float(common.get('press_depth', 0.002))
        body_depth = float(body['height'])
        bezel_depth = float(bezel['depth'])
        if (not all(math.isfinite(v) for v in (recess, travel, body_depth, bezel_depth))
                or recess < 0 or travel < 0 or body_depth <= 0 or bezel_depth <= 0):
            raise ValueError('call_panel circle: invalid button depth/recess/press_depth')
        back_at_press = layout['depth'] - recess + bezel_depth / 2 - body_depth / 2 - travel
        if back_at_press <= 0.002:
            raise ValueError('call_panel circle: pressed button intersects back plate')
    return params


def build_panels(spec: dict, ev_dir: Path, leafs: dict, resolved: dict) -> dict:
    """Build call_panel and control_panel conditionally.

    Auto-dependency rules:
        call_panel    is built iff `wall`  is enabled (hall structure exists).
        control_panel is built iff `cabin` is enabled (cabin interior exists).
    """
    sel = spec['selection']
    out: dict = {'call_panel': None, 'control_panel': None}

    if not is_skip(sel.get('wall')):
        cp_params = call_panel_params(spec)
        if leafs.get('button_hall_mount'):
            cp_params['button_mount'] = dict(leafs['button_hall_mount'])
        out['call_panel'] = ev_dir / 'panel' / cp_params['filename']
        load_builder(BUILDERS[('panel', 'call_panel')])(spec, cp_params, out['call_panel'],
                                                         variant='call_panel')

    if not is_skip(sel.get('cabin')):
        # The panel receives one resolved entry per semantic key so mixed
        # square/rectangle layouts author the matching bezel at every slot.
        ctrl_params = dict(spec['panel']['control_panel'])
        ctrl_params['button_slots'] = dict(leafs['button_cabin_by_key'])
        cabin_cfg = resolved['cabin']
        mount_span = (float(cabin_cfg['width'])
                      - float(cabin_cfg['door_opening'])) / 2.0
        mount_clearance = float(ctrl_params.get('cabin_mount_clearance', 0.02))
        max_panel_width = mount_span - 2.0 * mount_clearance
        if max_panel_width <= 0.0:
            raise ValueError(
                f"panel.control_panel: cabin front-right mount span "
                f"({mount_span:.3f} m) is smaller than twice mount clearance "
                f"({mount_clearance:.3f} m)")
        ctrl_params['max_panel_width'] = max_panel_width
        out['control_panel'] = ev_dir / 'panel' / ctrl_params['filename']
        load_builder(BUILDERS[('panel', 'control_panel')])(spec, ctrl_params, out['control_panel'],
                                                           variant='control_panel')
    return out


def build_cabin(spec: dict, ev_dir: Path, leafs: dict, panels: dict,
                resolved: dict) -> Path | None:
    """Build cabin assembly. Returns None if cabin is skipped."""
    sel = spec['selection']
    cabin_variant = sel.get('cabin')
    if is_skip(cabin_variant):
        return None

    cabin_params = dict(resolved['cabin'])
    # 평탄화(F2): make_cabin 이 control_panel 의 bezel 위치에 맞춰 key별 가동부 body 를
    # /cabin 직속 평탄 링크로 배치한다. None slot은 의도적인 빈 hole이다.
    cabin_params['button_slots'] = dict(leafs['button_cabin_by_key'])

    # Filter components to only what was actually built.
    # Door IS added here (C1): the door is mounted on the cabin so it travels
    # with the cabin. The top assembly no longer places a separate /World/door.
    # Component tuple shape: (group, instance_name, placement_key, usd_path) for
    # cabin_components (see build_leafs) and control_panel; cabin indicators add
    # an optional 5th element {'z_offset': float} (Z-stacking), and the cabin
    # door uses {'pos': (x, y, z)} for explicit placement.
    components = list(leafs['cabin_components'])
    if panels.get('control_panel'):
        components.append(('control_panel', 'control_panel',
                           'control_panel', panels['control_panel']))
    # cabin-side indicators: each entry = ONE physical indicator frame (its
    # screen list may host several planes). entry['type'] picks
    # INDICATOR_PLACEMENT; the wrapper prim is a placement container named
    # cabin_indicator (non-matching to the controller's screen regex), and the
    # controllable prims are the screen_<kind> planes the builder authors inside
    # it. Multiple cabin indicators are stacked along Z via a cumulative
    # z_offset (5th tuple element) so they don't overlap at the same slot.
    ext_cabin = spec.get('exterior', {})
    stack_gap = ext_cabin.get('vertical_gap', 0.05)
    cabin_stack_z = 0.0
    for i, (entry, cabin_ind_path) in enumerate(leafs.get('indicator_cabin', [])):
        half_h = indicator_mount_envelope(spec, entry['type'])['half_height']
        wrap = "cabin_indicator" if i == 0 else f"cabin_indicator_{i}"
        components.append(('indicator', wrap,
                           entry['type'], cabin_ind_path, {'z_offset': cabin_stack_z}))
        cabin_stack_z += 2 * half_h + stack_gap
    # cabin door (C1): cabin 에 부착 → cabin 과 함께 이동. +wall_t/2 보정은 cabin 의 기본
    # Y 배치를 상쇄해 도어를 내부 door_y 기준에 정렬한다. landing 문 도입 후 cabin 은
    # top assembly/assemble_cabin 에서 층 문 두께 + 1mm offset + shaft_clearance를
    # 반영해 배치한다. 캐빈 천장과 car 문이 닫힌 층 문 뒤로 통과할 공간을 확보한다.
    if leafs.get('door'):
        components.append(('door', 'door', sel.get('door'),
                           leafs['door'], {
                               'pos': (0.0,
                                       resolved['assembly']['car_door_reference_y'],
                                       0.0),
                           }))
    cabin_params['components'] = components

    cabin_out = ev_dir / 'cabin' / cabin_params['filename']
    load_builder(BUILDERS[('cabin', cabin_variant)])(spec, cabin_params, cabin_out,
                                                     variant=cabin_variant)
    return cabin_out


def _place_hall_side(stage, anchor, spec, leafs, panels, resolved, *,
                     parent_path, floor_id, floor_agnostic, rng, ext):
    """Place hall-side panel + buttons + indicator + lantern under `parent_path`.

    floor_agnostic=True → floor-비종속 generic prim 이름(up_btn/down_btn/indicator/lantern).
      런타임 조립이 이 USD 를 floor_<N> scope 아래 참조 → 컨트롤러가 floor 를 scope 에서 파생.
    floor_agnostic=False → 기존 baked 이름(floor_<N>_*). 두 경로가 동일 배치 수식을 공유.

    NOTE: wall/cabin/door 는 포함하지 않음(호출자 책임). call_panel 미존재 시 no-op.
    """
    if not panels.get('call_panel'):
        return

    cp = call_panel_params(spec)
    panel_w = cp['width']
    panel_h = cp['height']
    panel_depth = cp['depth']
    panel_half_w = panel_w / 2.0
    panel_half_h = panel_h / 2.0
    hole_1_z, hole_2_z = resolve_call_panel_layout(cp)['centers']

    btn_common = (spec.get('button') or {}).get('common', {})
    btn_wall_gap = btn_common.get('wall_gap', 0.005)
    btn_recess = btn_common.get('panel_recess', 0.0)
    button_mount_y = panel_depth - btn_wall_gap - btn_recess

    hall_geometry = resolved.get('hall')
    wall_geometry = resolved.get('wall')
    if not isinstance(hall_geometry, dict) or not isinstance(wall_geometry, dict):
        raise ValueError("hall-side placement requires resolved wall/hall geometry")
    wall_surface_y = float(hall_geometry['surface_y'])
    wall_top_z = float(hall_geometry['wall_top_z'])
    right_door_edge_x = float(hall_geometry['right_door_edge_x'])
    wall_width = float(wall_geometry['width'])
    vertical_gap = ext.get('vertical_gap', 0.05)
    wall_top_margin = ext.get('wall_top_margin', 0.02)
    ks = ext.get('ks_compliance', {})
    ks_btn_min = ks.get('button_z_min', 0.80)
    ks_btn_max = ks.get('button_z_max', 1.20)
    door_edge_gap_min = ks.get('door_edge_gap_min', 0.20)
    door_edge_gap_max = ks.get('door_edge_gap_max', 0.50)
    if float(door_edge_gap_max) < float(door_edge_gap_min):
        raise ValueError(
            f"exterior.ks_compliance.door_edge_gap_max "
            f"({float(door_edge_gap_max):.6f}) must be >= door_edge_gap_min "
            f"({float(door_edge_gap_min):.6f})")

    panel_z_lo = ks_btn_min - hole_2_z
    panel_z_hi = ks_btn_max - hole_1_z
    if panel_z_hi < panel_z_lo:
        raise ValueError(
            f"call_panel: button hole spread ({hole_1_z - hole_2_z:.3f} m) "
            f"exceeds KS-compliant Z range ({ks_btn_max - ks_btn_min:.3f} m). "
            f"Reduce panel.height or hole.spacing.")
    panel_z = rng.uniform(panel_z_lo, panel_z_hi)
    panel_x_lo = right_door_edge_x + door_edge_gap_min + panel_half_w
    panel_x_hi = right_door_edge_x + door_edge_gap_max + panel_half_w
    if panel_x_hi + panel_half_w > wall_width / 2.0:
        raise ValueError(
            f"call_panel X range exceeds wall: max outer edge="
            f"{panel_x_hi + panel_half_w:.6f} m, wall half-width="
            f"{wall_width / 2.0:.6f} m. Reduce "
            f"exterior.ks_compliance.door_edge_gap_max or panel.width.")
    panel_x = rng.uniform(panel_x_lo, panel_x_hi)

    validate_wall_mount(
        label='call_panel', center_x=panel_x, center_z=panel_z,
        width=panel_w, height=panel_h, wall_width=wall_width,
        wall_height=wall_top_z, top_margin=wall_top_margin)

    add_reference(stage, f'{parent_path}/panel', panels['call_panel'], anchor,
                  translate=(panel_x, wall_surface_y, panel_z))
    last_top_z = panel_z + panel_half_h

    if leafs.get('button_hall'):
        up_nm = 'up_btn' if floor_agnostic else f'floor_{floor_id}_up_btn'
        dn_nm = 'down_btn' if floor_agnostic else f'floor_{floor_id}_down_btn'
        add_reference(stage, f'{parent_path}/panel/{up_nm}', leafs['button_hall'], anchor,
                      translate=(0, button_mount_y, hole_1_z))
        add_reference(stage, f'{parent_path}/panel/{dn_nm}', leafs['button_hall'], anchor,
                      translate=(0, button_mount_y, hole_2_z))

    # Hall-side indicators: each entry = ONE physical indicator frame.
    door_head_z_hall = float(hall_geometry['door_head_z'])
    last_door_top_z = door_head_z_hall
    for i, (entry, hall_ind_path) in enumerate(leafs.get('indicator_hall', [])):
        ind_type = entry['type']
        base_wrap = 'indicator' if floor_agnostic else f'floor_{floor_id}_indicator'
        ind_wrap = base_wrap if i == 0 else f'{base_wrap}_{i}'
        ind_mount = indicator_mount_envelope(spec, ind_type)
        ind_half_h = ind_mount['half_height']
        if ind_type == 'horizontal':
            ind_x = 0.0
            ind_z = last_door_top_z + vertical_gap + ind_half_h
            last_door_top_z = ind_z + ind_half_h
        else:
            ind_x = panel_x
            ind_z = last_top_z + vertical_gap + ind_half_h
            last_top_z = ind_z + ind_half_h
        validate_wall_mount(
            label=f'hall indicator {ind_type}', center_x=ind_x, center_z=ind_z,
            width=ind_mount['width'], height=ind_mount['height'],
            wall_width=wall_width, wall_height=wall_top_z,
            top_margin=wall_top_margin)
        add_reference(stage, f'{parent_path}/{ind_wrap}', hall_ind_path, anchor,
                      translate=(ind_x, wall_surface_y, ind_z))

    if leafs.get('hall_lantern'):
        # 제어 대상은 lantern USD 내부 lens(up_lantern/down_lantern, generic).
        # wrapper 는 placement 컨테이너 — baked 는 floor_<N>_lantern(컨트롤러 fallback 이
        # 이 이름에서 floor 복구), agnostic 은 generic 'lantern'(조상 scope 에서 복구).
        lan_mount = leafs.get('hall_lantern_mount')
        if not isinstance(lan_mount, dict):
            raise ValueError(
                "hall_lantern was built without a validated mounting envelope")
        lan_half_h = float(lan_mount['half_height'])
        door_head_z = float(hall_geometry['door_head_z'])
        lan_clearance = ext.get('hall_lantern_above_door_gap', 0.05)
        lan_z = hall_lantern_placement_z(
            door_head_z=door_head_z,
            clearance=lan_clearance,
            last_top_z=last_top_z,
            vertical_gap=vertical_gap,
            wall_top_z=wall_top_z,
            half_height=lan_half_h,
            top_margin=wall_top_margin,
        )
        validate_wall_mount(
            label='hall lantern', center_x=panel_x, center_z=lan_z,
            width=lan_mount['width'], height=lan_mount['height'],
            wall_width=wall_width, wall_height=wall_top_z,
            top_margin=wall_top_margin)
        lan_wrap = 'lantern' if floor_agnostic else f'floor_{floor_id}_lantern'
        add_reference(stage, f'{parent_path}/{lan_wrap}', leafs['hall_lantern'], anchor,
                      translate=(panel_x, wall_surface_y, lan_z))


def build_top_assembly(spec: dict, ev_dir: Path, leafs: dict, panels: dict,
                       cabin_out: Path | None, resolved: dict) -> Path:
    """Compose <name>.usda — references whatever was actually built.

    Every reference is conditional on the corresponding asset existing, so
    partial builds (hall-only, cabin-only, or any subset) produce a coherent
    top-level scene without dangling references.
    """
    from pxr import Usd, UsdGeom, Gf, UsdPhysics, UsdLux

    out_path = ev_dir / f"{spec['name']}.usda"
    anchor = out_path.parent
    ext = spec.get('exterior', {})
    rng = random.Random(ext.get('seed', 42))
    # floor identifier used in instance prim names (validated in main()).
    floor_id = str(spec.get('floor', '0'))

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())

    scene = UsdPhysics.Scene.Define(stage, '/World/physics_scene')
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

    light = UsdLux.DistantLight.Define(stage, '/World/light')
    light.CreateIntensityAttr(3000)

    # Floor geometry is supplied by the referenced assets/environment.
    # Do not add a coplanar global floor to the elevator assembly.

    # ─── Wall + Door + Cabin at origin (each optional) ───
    if leafs.get('wall'):
        add_reference(stage, '/World/wall', leafs['wall'], anchor)
    # Landing(hall-side) door at the wall opening on the SHAFT side (-Y), right
    # behind the wall — part of the hall structure. Kinematic: the runtime
    # LandingDoorController mirrors the cabin door progress; static-closed (fills
    # the opening) when not driven. (+Y is the lobby — pusher/call_panel live
    # there, so the door must NOT open into it.)
    if leafs.get('landing_door'):
        add_reference(stage, '/World/landing_door', leafs['landing_door'], anchor)
    # Cabin door is mounted on the cabin (C1) — referenced inside build_cabin, not here.
    if cabin_out is not None:
        # The cabin USD authors its own origin at the door-opening center. The
        # wall occupies Y = ±wall_t/2, and the landing(hall) door sits right
        # behind it on the shaft side (-Y). The cabin (and its car door) is
        # shifted back by -(wall_t/2 + door_t) so the car door lands one
        # door-thickness behind the landing door (hall door outer, car door
        # inner) instead of overlapping it. door_t added only when a landing
        # door was built.
        add_reference(stage, '/World/cabin', cabin_out, anchor,
                      translate=(0, resolved['assembly']['cabin_root_y'], 0))

    # ─── Hall-side panel + buttons + indicator + hall_lantern ───
    # baked 단일 자산: /World 아래 floor_<N>_* 이름으로 배치 (floor_agnostic=False).
    # 동일 배치 로직을 build_hall_exterior 가 generic 이름으로 재사용한다.
    _place_hall_side(stage, anchor, spec, leafs, panels, resolved,
                     parent_path='/World', floor_id=floor_id, floor_agnostic=False,
                     rng=rng, ext=ext)

    stage.Save()
    return out_path


def build_hall_exterior(spec: dict, ev_dir: Path, leafs: dict, panels: dict,
                        resolved: dict) -> Path:
    """Phase 3b: floor-비종속 hall 외관 USD (wall+panel+buttons+indicator+lantern,
    도어/cabin 없음). 런타임 조립기가 floor_<N> scope 아래 재참조 → 모든 층 재사용."""
    from pxr import Usd, UsdGeom

    out_path = ev_dir / 'hall_exterior.usda'
    anchor = out_path.parent
    ext = spec.get('exterior', {})
    rng = random.Random(ext.get('seed', 42))

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/hall_exterior')
    stage.SetDefaultPrim(root.GetPrim())

    if leafs.get('wall'):
        add_reference(stage, '/hall_exterior/wall', leafs['wall'], anchor)
    # Landing(hall-side) door at the opening (+Y) — floor-agnostic, reused by
    # every floor slot at runtime; LandingDoorController drives the active floor.
    if leafs.get('landing_door'):
        add_reference(stage, '/hall_exterior/landing_door', leafs['landing_door'], anchor)
    _place_hall_side(stage, anchor, spec, leafs, panels, resolved,
                     parent_path='/hall_exterior', floor_id='0', floor_agnostic=True,
                     rng=rng, ext=ext)

    stage.Save()
    return out_path


def build_stub(spec: dict, ev_dir: Path, resolved: dict) -> Path:
    """Phase 3b: 중간 정차층 최소 외관 USD (바닥+최소 벽, 제어 prim 없음)."""
    out_path = ev_dir / 'stub.usda'
    load_builder(BASE_DIR / 'stub' / 'make_stub.py')(
        spec, {
            'prim_name': 'stub',
            'wall': dict(resolved['wall']),
            'floor': dict(resolved['hall_floor']),
        }, out_path)
    return out_path


def print_plan(spec: dict, ev_dir: Path, resolved: dict) -> None:
    """Print the build plan without touching USDs (--dry-run)."""
    sel = spec['selection']
    print(f"Build plan for elevator '{spec['name']}'")
    print(f"  output dir: {ev_dir}")
    print(f"  selection:")
    for k, v in sel.items():
        print(f"    {k}: {v}")
    def line(name, key, multi=False):
        val = sel.get(key)
        if is_skip(val):
            print(f"    {name}: (skipped)")
        elif multi:
            print(f"    {name}.{val}")
        else:
            print(f"    {name}.{val}")

    print(f"  builders (leaf):")
    line('wall',         'wall')
    button_selection = parse_button_sel(spec, sel.get('button'))
    cabin_variants = resolve_cabin_button_variants(spec, button_selection)
    print(f"    button.hall: {button_selection['hall'] or '(skipped)'}")
    print(f"    button.cabin.default: "
          f"{button_selection['cabin_default'] or '(skipped)'}")
    overrides = button_selection['cabin_overrides']
    print(f"    button.cabin.overrides: {overrides or '(none)'}")
    slot_overrides = ((spec.get('panel') or {}).get('control_panel') or {}).get(
        'slot_overrides') or {}
    print(f"    panel.control_panel.slot_overrides: "
          f"{slot_overrides or '(none)'}")
    used_cabin = {key: value for key, value in cabin_variants.items()
                  if value != button_selection['cabin_default']}
    if used_cabin:
        print(f"    resolved cabin exceptions: {used_cabin}")
    hall_inds, cabin_inds = parse_indicator_sel(sel.get('indicator'))
    fmt = lambda lst: [f"{e['type']}/{'+'.join(e['screen'])}" for e in lst] if lst else '(skipped)'
    print(f"    indicator.hall: {fmt(hall_inds)}")
    print(f"    indicator.cabin: {fmt(cabin_inds)}")
    lantern_selection = parse_hall_lantern_sel(
        spec, sel.get('hall_lantern'))
    if lantern_selection is None:
        print("    hall_lantern: (skipped)")
    else:
        mount = hall_lantern_mount_envelope(spec, lantern_selection)
        filename = spec['hall_lantern'][
            lantern_selection['catalog_key']]['filename']
        print(
            "    hall_lantern: "
            f"{lantern_selection['shape']}/"
            f"{lantern_selection['layout']}/"
            f"{lantern_selection['direction']} -> {filename} "
            f"(mount={mount['width']:.3f}x{mount['height']:.3f}x"
            f"{mount['depth']:.3f}m)")
    line('door',         'door')
    door_sel = sel.get('door')
    if not is_skip(door_sel):
        if ('landing_door', door_sel) in BUILDERS:
            print(f"    landing_door: (auto — hall-side door mirrors door.{door_sel})")
        else:
            print(f"    landing_door: (none — no landing builder for door.{door_sel})")
    for cc in sel.get('cabin_components', []):
        print(f"    cabin_component.{cc['type']}.{cc['variant']}")
    print(f"  builders (composite, auto-derived):")
    if not is_skip(sel.get('wall')):
        cp_layout = resolve_call_panel_layout(call_panel_params(spec))
        print(f"    panel.call_panel: {cp_layout['shape']} "
              f"({cp_layout['width']:.3f} x {cp_layout['height']:.3f} m)")
    else:
        print(f"    panel.call_panel: (auto-skipped — wall skipped)")
    if not is_skip(sel.get('cabin')):
        print(f"    panel.control_panel")
    else:
        print(f"    panel.control_panel: (auto-skipped — cabin skipped)")
    print(f"  builders (assembly):")
    line('cabin', 'cabin')
    print(f"    elevator (top-level)")
    if not is_skip(sel.get('wall')):
        print(f"  runtime library (Phase 3b): hall_exterior.usda + stub.usda")
    assembly = resolved['assembly']
    print(f"  resolved geometry:")
    print(f"    doorway: {resolved['doorway']['width']:.3f} x "
          f"{resolved['doorway']['height']:.3f} m")
    if resolved.get('wall'):
        wall = resolved['wall']
        print(f"    wall: {wall['width']:.3f} x {wall['height']:.3f} x "
              f"{wall['thickness']:.3f} m")
    print(f"    landing_door_present: {assembly['landing_door_present']}")
    print(f"    cabin_root_y: {assembly['cabin_root_y']:.6f} m")


def prepare_build(source: dict) -> tuple[dict, dict]:
    """Normalize an editable spec on a private copy shared by CLI and GUI builds."""
    if not isinstance(source, dict):
        raise ValueError("spec must be a YAML mapping")
    spec = copy.deepcopy(source)
    if not spec.get('name'):
        raise ValueError("missing required `name:` field")

    # ── building 섹션: 빌딩/씬 레벨 설정 (단일 출처) ──
    # build_floor: 이 자산이 표현할 층 — instance prim 네이밍에 사용
    #   (floor_5_up_btn, cabin_5_btn, floor_5_left_door, ...). int/str 허용 → 문자열화.
    # floors: 전체 층 목록 → control_panel COP 버튼 라벨로 주입 (panel.control_panel.floors
    #   는 yaml 에서 제거됨, building.floors 가 단일 출처).
    building = spec.get('building') or {}
    build_floor = building.get('build_floor', spec.get('floor'))  # legacy top-level fallback
    if build_floor is None:
        raise ValueError("missing `building.build_floor` (used for instance prim naming)")
    spec['floor'] = str(build_floor)
    if building.get('floors'):
        cp = (spec.get('panel') or {}).get('control_panel')
        if cp is not None:
            cp['floors'] = list(building['floors'])

    # Normalize selection to a dict so downstream `spec['selection'].get(...)`
    # is always safe (None yaml or missing key would otherwise crash).
    if not spec.get('selection'):
        spec['selection'] = {}
    sel = spec['selection']

    if is_skip(sel.get('wall')) and is_skip(sel.get('cabin')):
        raise ValueError("both `wall` and `cabin` are skipped — nothing to build")

    if not spec.get('output_root'):
        raise ValueError("missing required `output_root:` field")
    resolved = resolve_elevator_geometry(spec)
    parse_call_panel_sel(spec)
    if not is_skip(sel.get('wall')):
        call_panel_params(spec)
    return spec, resolved


def author_staged_build(spec: dict, resolved: dict, staging_dir: Path) -> Path:
    """Author and validate the entire publishable set in an empty staging directory."""
    print("[2/6] building leaf USDs ...", flush=True)
    leafs = build_leafs(spec, staging_dir, resolved)
    print("[3/6] building panel USDs ...", flush=True)
    panels = build_panels(spec, staging_dir, leafs, resolved)
    print("[4/6] building cabin assembly ...", flush=True)
    cabin_out = build_cabin(spec, staging_dir, leafs, panels, resolved)
    print(f"[5/6] building {spec['name']}.usda (top assembly) ...", flush=True)
    top = build_top_assembly(spec, staging_dir, leafs, panels, cabin_out, resolved)
    lib = []
    if panels.get('call_panel'):
        lib.append(build_hall_exterior(spec, staging_dir, leafs, panels, resolved))
        lib.append(build_stub(spec, staging_dir, resolved))
    print("[verify] opening generated USDs and checking authored AABBs ...", flush=True)
    validate_staged_build(spec, resolved, staging_dir, leafs, cabin_out, top, lib)
    generated = sorted(str(p.relative_to(staging_dir)) for p in staging_dir.rglob('*') if p.is_file())
    _write_yaml_atomic(staging_dir / f"{spec['name']}_spec.yaml",
                       _canonical_manifest_spec(spec, resolved, generated))
    return top


def main() -> int:
    args = parse_args()
    spec_path = Path(args.spec).resolve() if args.spec else BASE_DIR / 'elevator.yaml'
    try:
        with spec_path.open(encoding='utf-8') as f:
            source = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        print(f"[error] {spec_path}: {exc}", file=sys.stderr)
        return 1
    if args.gui:
        from elevator_editor import run_editor
        return run_editor(source)

    try:
        spec, resolved = prepare_build(source)
        ev_dir = Path(spec['output_root'])
    except Exception as exc:
        print(f"[error] geometry resolution failed: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print_plan(spec, ev_dir, resolved)
        return 0

    ev_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(
        prefix=f".{ev_dir.name}.build-", dir=str(ev_dir.parent)))
    print(f"[1/6] validated geometry; staging={staging_dir}")

    # Boot SimulationApp ONCE for the whole build.
    # This pipeline only authors USD (no rendering), so no X server is needed.
    # Dropping DISPLAY stops Isaac Sim from opening an X connection that would
    # otherwise print "X connection to :0 broken ..." noise on shutdown.
    os.environ.pop("DISPLAY", None)
    try:
        from isaacsim import SimulationApp  # noqa: WPS433
        app = SimulationApp({"headless": True})
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    try:
        top = author_staged_build(spec, resolved, staging_dir)
        print(f"[6/6] publishing validated staging build -> {ev_dir}", flush=True)
        publish_staged_build(staging_dir, ev_dir)

        published_top = ev_dir / top.relative_to(staging_dir)
        print(f"\nSuccess. Elevator '{spec['name']}' built at:\n  {published_top}",
              flush=True)
        for library in ('hall_exterior.usda', 'stub.usda'):
            if (staging_dir / library).is_file():
                print(f"  + {library}", flush=True)
        return 0
    except Exception as exc:
        # Print traceback to stdout (unbuffered) before SimulationApp shutdown
        # potentially truncates stderr output.
        import traceback
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        return 1
    finally:
        app.close()
        shutil.rmtree(staging_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
