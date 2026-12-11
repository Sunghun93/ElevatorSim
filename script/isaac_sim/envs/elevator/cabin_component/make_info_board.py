"""Info board geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path

Flat info panel. Origin = attachment face center.
    X: width direction (center = 0)
    Y: away from wall (attachment face = 0, +Y = protrude)
    Z: height direction (center = 0)
"""

from __future__ import annotations

from pathlib import Path


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prim_name = params['prim_name']

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root_prim_path = f'/{prim_name}'
    root = UsdGeom.Xform.Define(stage, root_prim_path)
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'{root_prim_path}/looks')

    # Material
    mat_config = params['material']
    mat_path = f'{root_prim_path}/looks/info_board_material'
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f'{mat_path}/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mat_config['diffuse']))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(mat_config['roughness'])
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(mat_config['metallic'])
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')

    # Board
    w = params['width']
    h = params['height']
    t = params['thickness']

    cube = UsdGeom.Cube.Define(stage, f'{root_prim_path}/board')
    cube.CreateSizeAttr(1.0)
    cube_xform = UsdGeom.Xformable(cube)
    cube_xform.AddTranslateOp().Set(Gf.Vec3d(0, t / 2, 0))
    cube_xform.AddScaleOp().Set(Gf.Vec3d(w, t, h))
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/cabin_component')
    standalone_spec = {}
    standalone_params = {
        'filename': 'info_board.usda',
        'prim_name': 'info_board',
        'width': 0.3,
        'height': 0.2,
        'thickness': 0.003,
        'material': {'diffuse': [0.1, 0.1, 0.12], 'roughness': 0.8, 'metallic': 0.0},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
