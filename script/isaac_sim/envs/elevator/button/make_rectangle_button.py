"""Rectangle button geometry builder.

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

    outer_size = bezel.get('outer_size')
    outer_w = bezel.get('outer_w', outer_size)
    outer_h = bezel.get('outer_h', outer_size)
    if outer_w is None or outer_h is None:
        raise ValueError(
            "rectangle button bezel requires outer_w/outer_h or legacy outer_size")
    outer_w = float(outer_w)
    outer_h = float(outer_h)
    inner_w = float(bezel['inner_w'])
    inner_h = float(bezel['inner_h'])
    body_w = float(body['width'])
    body_h = float(body['height'])
    if not (0.0 < body_w < inner_w < outer_w
            and 0.0 < body_h < inner_h < outer_h):
        raise ValueError(
            f"rectangle button requires body < inner bore < outer bezel on "
            f"both axes. Got body=({body_w}, {body_h}), "
            f"inner=({inner_w}, {inner_h}), outer=({outer_w}, {outer_h}).")

    bezel_mesh = create_rounded_bezel(
        stage, f'/{prim_name}/bezel',
        outer_w=outer_w,
        outer_h=outer_h,
        inner_w=inner_w,
        inner_h=inner_h,
        depth=bezel['depth'],
        corner_radius=bezel.get('corner_r', 0.0),
        corner_segments=8)

    body_mesh, body_outline_count = create_rounded_body(
        stage, f'/{prim_name}/body',
        width=body['width'],
        height_z=body['height'],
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
        'filename': 'rectangle_btn.usda',
        'prim_name': 'rectangle_btn',
        'body':  {'width': 0.14, 'height': 0.04, 'depth': 0.013, 'corner_r': 0.004},
        'bezel': {'outer_w': 0.15, 'outer_h': 0.05,
                  'inner_w': 0.1405, 'inner_h': 0.0405,
                  'depth': 0.009, 'corner_r': 0.0},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
