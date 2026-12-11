"""Square button geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

import sys
from pathlib import Path

_BUTTON_DIR = str(Path(__file__).resolve().parent)
if _BUTTON_DIR not in sys.path:
    sys.path.insert(0, _BUTTON_DIR)
from button_geometry import create_button_stage, create_rounded_bezel, create_rounded_body, mount_button


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    out_path = Path(out_path)

    prim_name = params['prim_name']
    body = params['body']
    bezel = params['bezel']
    common = (spec.get('button') or {}).get('common', {})
    stage = create_button_stage(out_path, prim_name)

    if bezel['inner_size'] >= bezel['outer_size']:
        raise ValueError(
            f"square button bezel: inner_size ({bezel['inner_size']}) must be "
            f"smaller than outer_size ({bezel['outer_size']}). "
            f"Enlarge outer_size or reduce inner_size.")

    bezel_mesh = create_rounded_bezel(
        stage, f'/{prim_name}/bezel',
        outer_w=bezel['outer_size'],
        outer_h=bezel['outer_size'],
        inner_w=bezel['inner_size'],
        inner_h=bezel['inner_size'],
        depth=bezel['depth'],
        corner_radius=bezel.get('corner_r', 0.0),
        corner_segments=8)

    body_mesh, body_outline_count = create_rounded_body(
        stage, f'/{prim_name}/body',
        width=body['size'],
        height_z=body['size'],
        depth=body['depth'],
        corner_radius=body.get('corner_r', 0.0),
        corner_segments=8)
    mount_button(body_mesh, bezel_mesh, body_outline_count, bezel['depth'], common)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/button')
    standalone_spec = {'button': {'common': {'wall_gap': 0.005, 'press_depth': 0.002}}}
    standalone_params = {
        'filename': 'square_btn.usda',
        'prim_name': 'square_btn',
        'body':  {'size': 0.03, 'depth': 0.01, 'corner_r': 0.004},
        'bezel': {'outer_size': 0.050, 'inner_size': 0.031, 'depth': 0.003, 'corner_r': 0.0},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
