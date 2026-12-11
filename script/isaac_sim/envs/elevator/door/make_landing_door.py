"""Landing (hall-side) door geometry builder — kinematic, controller-driven.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path

cabin 문(make_center_opening_door)과 다른 점:
  - 같은 shaft 쪽(-Y)에 배치하되 **벽 바로 뒤**(cabin 문은 door 두께만큼 더 안쪽). +Y 는
    로비(pusher·call_panel)라 거기서 열리면 충돌 → real elevator: hall 문 바깥/car 문 안쪽.
  - joint/drive 없음 → 각 패널 = **kinematic RigidBody**. 런타임 LandingDoorController 가
    cabin 문 progress 를 미러해 set_world_poses(closed + progress×openX) 로 구동한다.
  - 패널 이름 landing_left_door / landing_right_door, 열림 변위 = landing:openX (∓panel_w).

설계 근거: docs/failures/2026-06-18-door-articulation-and-drive (정확 pose + 안 밀림 →
kinematic) + 2026-06-18-landing-door-lobby-side (샤프트 -Y 배치). cabin 문이 이미 kinematic
위치-설정이라 같은 progress 를 미러하면 lockstep 동기.
"""

from __future__ import annotations

from pathlib import Path


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, Gf, UsdPhysics, Sdf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prim_name = params['prim_name']
    panel_width = params['panel_width']

    door_height = params['height']
    door_thickness = params['thickness']
    wall_thickness = params['wall_thickness']

    # shaft 쪽(-Y): cabin 문과 같은 쪽, 벽 바로 뒤(개구부). +Y 는 로비(pusher·call_panel)라
    # 거기서 열리면 충돌 → hall(landing) 문이 바깥, car(cabin) 문이 안쪽. cabin 은 door 두께만큼
    # 더 뒤로 밀려(assemble_cabin / build_top_assembly) landing 문(-0.101)과 안 겹친다.
    door_y = -(wall_thickness / 2 + door_thickness / 2 + 0.001)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'/{prim_name}/looks')

    def make_panel(path, width, height, thickness, position, open_x):
        """landing 패널 = kinematic RigidBody. joint 없음 — 컨트롤러가 위치 구동.
           닫힘 = authored X, 열림 = +open_x. CollisionAPI 로 로봇/대상과 충돌."""
        cube = UsdGeom.Cube.Define(stage, path)
        cube.GetSizeAttr().Set(1.0)
        xformable = UsdGeom.Xformable(cube)
        xformable.AddTranslateOp().Set(Gf.Vec3d(*position))
        xformable.AddScaleOp().Set(Gf.Vec3f(width, thickness, height))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        rigid_body = UsdPhysics.RigidBodyAPI.Apply(prim)
        rigid_body.CreateKinematicEnabledAttr(True)   # 무한질량·중력무시, set_world_poses 로 구동
        # 열림 변위(컨트롤러가 progress×openX 로 읽음). cabin:openX 와 동일 의미, landing 네임스페이스.
        prim.CreateAttribute('landing:openX', Sdf.ValueTypeNames.Float).Set(float(open_x))
        return prim

    # Left(열리면 -X), Right(열리면 +X) — cabin 문과 동일 방향이라 나란히 개폐.
    left_panel = make_panel(f'/{prim_name}/landing_left_door', panel_width, door_height, door_thickness,
                            (-panel_width / 2, door_y, door_height / 2), open_x=-panel_width)
    right_panel = make_panel(f'/{prim_name}/landing_right_door', panel_width, door_height, door_thickness,
                             (panel_width / 2, door_y, door_height / 2), open_x=panel_width)

    # 닫힘 시 두 패널이 중앙(x=0)에서 맞닿음 — kinematic 끼리 상호 contact 만 필터(서로 통과,
    # 로봇/외부와는 정상 충돌 유지). cabin 문과 동일 패턴.
    filtered = UsdPhysics.FilteredPairsAPI.Apply(left_panel)
    filtered.CreateFilteredPairsRel().AddTarget(right_panel.GetPath())

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/door')
    standalone_spec = {}
    standalone_params = {
        'filename': 'landing_door.usda',
        'prim_name': 'landing_door',
        'panel_width': 0.6,
        'height': 2.1,
        'thickness': 0.05,
        'wall_thickness': 0.15,
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
