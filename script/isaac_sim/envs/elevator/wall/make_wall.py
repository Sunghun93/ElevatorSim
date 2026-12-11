"""Exterior wall geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

from pathlib import Path


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, Gf, UsdPhysics, UsdLux

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prim_name = params['prim_name']
    wall_w = params['width']
    wall_h = params['height']
    wall_t = params['thickness']

    opening = params['opening']
    opening_w = opening['width']
    opening_h = opening['height']

    floor = params['floor']
    floor_w = floor['width']
    floor_d = floor['depth']
    floor_t = floor['thickness']

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'/{prim_name}/looks')

    def make_box(prim_path, w, h, d, pos):
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(w, d, h))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube

    half_opening_w = opening_w / 2.0
    half_wall_w = wall_w / 2.0

    # Top wall (above opening)
    top_h = wall_h - opening_h
    if top_h > 0:
        make_box(f'/{prim_name}/top_wall',
                 w=wall_w, h=top_h, d=wall_t,
                 pos=(0, 0, opening_h + top_h / 2))

    # Left wall
    left_w = half_wall_w - half_opening_w
    if left_w > 0:
        make_box(f'/{prim_name}/left_wall',
                 w=left_w, h=opening_h, d=wall_t,
                 pos=(-(half_opening_w + left_w / 2), 0, opening_h / 2))

    # Right wall
    right_w = half_wall_w - half_opening_w
    if right_w > 0:
        make_box(f'/{prim_name}/right_wall',
                 w=right_w, h=opening_h, d=wall_t,
                 pos=(half_opening_w + right_w / 2, 0, opening_h / 2))

    # Floor — 로비(+Y) 쪽에만 둔다. 뒷변을 벽 뒷면(-wall_t/2)에 맞춰 +Y 로 배치
    # (pos y = -wall_t/2 + floor_d/2). 과거 중앙 배치(y=0 → y∈[-d/2,+d/2])는 shaft(-Y)까지
    # 덮어, -Y(shaft)에서만 오르내리는 cabin 이 위층 바닥을 관통해 보였다(2026-06-19 수정).
    make_box(f'/{prim_name}/floor',
             w=floor_w, h=floor_t, d=floor_d,
             pos=(0, -wall_t / 2 + floor_d / 2, -floor_t / 2))

    # Light
    light = UsdLux.DistantLight.Define(stage, f'/{prim_name}/light')
    light.CreateIntensityAttr(3000)

    # Physics scene
    scene = UsdPhysics.Scene.Define(stage, f'/{prim_name}/physics_scene')
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/wall')
    standalone_spec = {}
    standalone_params = {
        'filename': 'exterior_wall.usda',
        'prim_name': 'exterior_wall',
        'width': 4.0,
        'height': 3.0,
        'thickness': 0.15,
        'opening': {'width': 1.0, 'height': 2.2},
        'floor': {'width': 4.0, 'depth': 3.0, 'thickness': 0.1},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
