"""Ellipse (stadium) button geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_BUTTON_DIR = str(Path(__file__).resolve().parent)
if _BUTTON_DIR not in sys.path:
    sys.path.insert(0, _BUTTON_DIR)
from button_geometry import create_bezel, create_body, create_button_stage, mount_button


def _stadium_outline(width, height_z, arc_segments):
    radius = width / 2.0

    straight_half = (height_z - width) / 2.0
    if straight_half < 0:
        straight_half = 0

    outline = []

    for i in range(arc_segments + 1):
        angle = -math.pi / 2 + math.pi * i / arc_segments
        x = radius * math.cos(angle)
        z = straight_half + radius * math.sin(angle)
        outline.append((x, z))

    for i in range(arc_segments + 1):
        angle = math.pi / 2 + math.pi * i / arc_segments
        x = radius * math.cos(angle)
        z = -straight_half + radius * math.sin(angle)
        outline.append((x, z))

    return outline


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    out_path = Path(out_path)

    prim_name = params['prim_name']
    body = params['body']
    bezel = params['bezel']
    common = (spec.get('button') or {}).get('common', {})
    stage = create_button_stage(out_path, prim_name)

    if bezel['inner_w'] >= bezel['outer_w'] or bezel['inner_h'] >= bezel['outer_h']:
        raise ValueError(
            f"ellipse button bezel: inner_w/h must be smaller than outer_w/h. "
            f"Got outer=({bezel['outer_w']}, {bezel['outer_h']}), "
            f"inner=({bezel['inner_w']}, {bezel['inner_h']}). "
            f"Enlarge outer or reduce inner.")

    outer = _stadium_outline(bezel['outer_w'], bezel['outer_h'], 16)
    inner = _stadium_outline(bezel['inner_w'], bezel['inner_h'], 16)
    bezel_mesh = create_bezel(stage, f'/{prim_name}/bezel', outer, inner, bezel['depth'])
    outline = _stadium_outline(body['width'], body['height_z'], 16)
    body_mesh, body_outline_count = create_body(
        stage, f'/{prim_name}/body', outline, body['width'], body['height_z'], body['depth'])
    mount_button(body_mesh, bezel_mesh, body_outline_count, bezel['depth'], common)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/button')
    standalone_spec = {'button': {'common': {'wall_gap': 0.005, 'press_depth': 0.002}}}
    standalone_params = {
        'filename': 'ellipse_btn.usda',
        'prim_name': 'ellipse_btn',
        'body':  {'width': 0.025, 'height_z': 0.04, 'depth': 0.01},
        'bezel': {'outer_w': 0.031, 'outer_h': 0.046, 'inner_w': 0.026, 'inner_h': 0.041, 'depth': 0.003},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
