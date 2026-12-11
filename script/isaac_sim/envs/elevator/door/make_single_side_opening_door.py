"""Single side opening door geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

import sys
from pathlib import Path

# door_drive_physics 는 같은 디렉토리 standalone 모듈 — 빌더가 importlib 로 독립 로드되므로
# sys.path 보강 후 import. pxr 은 헬퍼 내부 lazy import 라 본 import 는 부팅 영향 없음.
_DOOR_DIR = str(Path(__file__).resolve().parent)
if _DOOR_DIR not in sys.path:
    sys.path.insert(0, _DOOR_DIR)
from door_drive_physics import create_cabin_door_stage, create_driven_panel


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    out_path = Path(out_path)
    width = params['side_width']
    y = -(params['wall_thickness'] / 2 + params['thickness'] / 2 + 0.001)
    stage = create_cabin_door_stage(out_path, params['prim_name'])
    create_driven_panel(stage, 'cabin_single_door', params,
                        width=width, x=0, y=y, open_x=width)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/door')
    standalone_spec = {}
    standalone_params = {
        'filename': 'side_opening_door.usda',
        'prim_name': 'side_opening_door',
        'side_width': 0.9,
        'height': 2.1,
        'thickness': 0.05,
        'wall_thickness': 0.15,
        'stiffness': 5000.0,
        'damping': 500.0,
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
