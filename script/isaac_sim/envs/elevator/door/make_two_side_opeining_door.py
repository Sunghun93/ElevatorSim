"""Two-speed side opening door geometry builder.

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
from door_drive_physics import apply_door_drive


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, Gf, UsdPhysics, Sdf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prim_name = params['prim_name']
    front_w = params['front_width']
    rear_w = params['rear_width']
    # Door is mounted on the cabin (C1) → prims named cabin_* (floor-independent).

    door_h = params['height']
    wall_t = params['wall_thickness']
    # runner가 door.common의 drive tuning을 resolved params로 주입한다.
    drive_stiffness = params.get('stiffness')
    drive_damping = params.get('damping')

    door_t = params['thickness']
    panel_gap = params['panel_gap']

    door_y_base = -(wall_t / 2 + door_t + panel_gap + 0.001)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'/{prim_name}/looks')

    # door_anchor: 정적 앵커(빈 Xform). cabin 에 참조되면 PhysX 가 최근접 RigidBody 조상
    # = cabin_frame 으로 해석 → door_joint body0 가 cabin_frame 링크가 된다(버튼 bezel 패턴).
    anchor_path = f'/{prim_name}/door_anchor'
    UsdGeom.Xform.Define(stage, anchor_path)
    anchor_prim = stage.GetPrimAtPath(anchor_path)

    def make_panel(path, w, h, t, pos, open_x):
        """도어 패널 = articulation 링크(door_joint: Prismatic X + position drive).
           닫힘 = joint 0(authored X), 열림 = open_x(+X). two-speed fast/slow 는 개폐
           '속도'(컨트롤러 A5)로, 이동량 차이는 패널별 open_x(=limit)로 구현."""
        cube = UsdGeom.Cube.Define(stage, path)
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(w, t, h))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        # cabin:openX 유지(DoorController 가 열림 목표로 읽음; = door_joint upper limit).
        prim.CreateAttribute('cabin:openX', Sdf.ValueTypeNames.Float).Set(float(open_x))
        drive_kwargs = {}
        if drive_stiffness is not None:
            drive_kwargs['stiffness'] = float(drive_stiffness)
        if drive_damping is not None:
            drive_kwargs['damping'] = float(drive_damping)
        apply_door_drive(prim, anchor_prim, open_x=open_x, **drive_kwargs)

    # Rear panel (느림: rear_w+front_w 만큼 +X) / Front panel (빠름: front_w 만큼 +X)
    rear_y = door_y_base - panel_gap / 2 - door_t / 2
    make_panel(f'/{prim_name}/cabin_left_door', rear_w, door_h, door_t,
               (-rear_w / 2, rear_y, door_h / 2), open_x=rear_w + front_w)

    front_y = door_y_base + panel_gap / 2 + door_t / 2
    make_panel(f'/{prim_name}/cabin_right_door', front_w, door_h, door_t,
               (front_w / 2, front_y, door_h / 2), open_x=front_w)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/door')
    standalone_spec = {}
    standalone_params = {
        'filename': 'two_speed_side_door.usda',
        'prim_name': 'two_speed_side_door',
        'thickness': 0.04,
        'front_width': 0.9,
        'rear_width': 0.9,
        'panel_gap': 0.01,
        'height': 2.1,
        'wall_thickness': 0.15,
        'stiffness': 5000.0,
        'damping': 500.0,
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
