"""Ceiling rect light panel builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path

Emissive rect light panel. Origin = ceiling attachment face center.
    X: width (center = 0)
    Y: length (center = 0)
    Z: ceiling downward (attachment face = 0, -Z = recessed)
"""

from __future__ import annotations

from pathlib import Path


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, UsdShade, UsdLux, Gf, Sdf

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

    # Emissive material
    color = params['color']
    mat_path = f'{root_prim_path}/looks/light_material'
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f'{mat_path}/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.9)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')

    # Panel
    w = params['width']
    l = params['length']
    d = params['depth']

    cube = UsdGeom.Cube.Define(stage, f'{root_prim_path}/panel')
    cube.CreateSizeAttr(1.0)
    cube_xform = UsdGeom.Xformable(cube)
    cube_xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, -d / 2))
    cube_xform.AddScaleOp().Set(Gf.Vec3d(w, l, d))
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)

    # Light (UsdLuxRectLight) attached at emissive face (Z=-d) facing -Z
    intensity = params['intensity']
    exposure = params['exposure']
    enable_shadow = params['enable_shadow']

    light = UsdLux.RectLight.Define(stage, f'{root_prim_path}/light')
    light.CreateWidthAttr(w)
    light.CreateHeightAttr(l)
    light.CreateIntensityAttr(intensity)
    light.CreateExposureAttr(exposure)
    light.CreateColorAttr(Gf.Vec3f(*color))
    UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(0, 0, -d))

    shadow_api = UsdLux.ShadowAPI.Apply(light.GetPrim())
    shadow_api.CreateShadowEnableAttr(enable_shadow)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/cabin_component')
    standalone_spec = {}
    standalone_params = {
        'filename': 'inside_long_light.usda',
        'prim_name': 'inside_rect_light',
        'width': 0.02,
        'length': 0.6,
        'depth': 0.002,
        'color': [1.0, 0.95, 0.9],
        'intensity': 5000,
        'exposure': 0.0,
        'enable_shadow': True,
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
