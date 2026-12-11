"""Stop-stub geometry builder (Phase 3b).

중간 정차층의 최소 외관 — 바닥 slab + 좌/우/뒤 최소 벽 (도어/패널/제어 prim 없음).
런타임 조립기가 floor_<N> scope 아래 height(N) 로 참조한다. floor-비종속.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

from pathlib import Path


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, Gf, UsdPhysics

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prim_name = params.get('prim_name', 'stub')
    # build_elevator의 geometry resolver가 hall wall/floor 치수를 주입한다.
    wall = params['wall']
    floor = params['floor']
    width = float(wall['width'])
    depth = float(floor['depth'])
    height = float(wall['height'])
    wall_t = float(wall['thickness'])
    slab_t = float(floor['thickness'])

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(root.GetPrim())

    def _box(name, size, pos):
        c = UsdGeom.Cube.Define(stage, f'/{prim_name}/{name}')
        c.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        return c

    # 바닥 slab (Z 중심을 -slab_t/2 로 두어 윗면이 Z=0)
    _box('floor_slab', (width, depth, slab_t), (0, -depth / 2.0, -slab_t / 2.0))
    # 뒷벽 (hall 반대편), 좌/우 벽 — 최소 장식. (전면=개구부, 벽 없음)
    _box('back_wall',  (width, wall_t, height), (0, -depth + wall_t / 2.0, height / 2.0))
    _box('left_wall',  (wall_t, depth, height), (-width / 2.0 + wall_t / 2.0, -depth / 2.0, height / 2.0))
    _box('right_wall', (wall_t, depth, height), (width / 2.0 - wall_t / 2.0, -depth / 2.0, height / 2.0))

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/stub')
    build({}, {
        'prim_name': 'stub',
        'wall': {'width': 4.0, 'height': 3.0, 'thickness': 0.15},
        'floor': {'width': 4.0, 'depth': 3.0, 'thickness': 0.1},
    }, out_dir / 'stub.usda')
    print(f"Saved stub to {out_dir / 'stub.usda'}")
    app.close()
