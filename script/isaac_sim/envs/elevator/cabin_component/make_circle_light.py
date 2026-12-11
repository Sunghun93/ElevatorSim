"""Ceiling circle light panel builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path

Emissive circular panel (mesh, segmented). Origin = ceiling attachment face center.
    X: left-right (center = 0)
    Y: front-back (center = 0)
    Z: ceiling downward (attachment face = 0, -Z = recessed)
"""

from __future__ import annotations

import math
from pathlib import Path


def _create_cylinder_mesh(stage, path, radius, half_depth, segments=32):
    from pxr import UsdGeom, Gf, Sdf, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)

    points = []
    normals = []
    uvs = []
    face_counts = []
    face_indices = []

    # Side surface
    for i in range(segments + 1):
        angle = 2.0 * math.pi * i / segments
        c, s = math.cos(angle), math.sin(angle)
        u = i / segments

        # Top ring (Z = 0, ceiling face)
        points.append(Gf.Vec3f(c * radius, s * radius, 0))
        normals.append(Gf.Vec3f(c, s, 0))
        uvs.append(Gf.Vec2f(u, 1))

        # Bottom ring (Z = -depth)
        points.append(Gf.Vec3f(c * radius, s * radius, -2 * half_depth))
        normals.append(Gf.Vec3f(c, s, 0))
        uvs.append(Gf.Vec2f(u, 0))

    for i in range(segments):
        base = i * 2
        face_counts.append(4)
        face_indices.extend([base, base + 1, base + 3, base + 2])

    # Bottom cap (emissive face, -Z direction)
    ci = len(points)
    points.append(Gf.Vec3f(0, 0, -2 * half_depth))
    normals.append(Gf.Vec3f(0, 0, -1))
    uvs.append(Gf.Vec2f(0.5, 0.5))

    rs = len(points)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        c, s = math.cos(angle), math.sin(angle)
        points.append(Gf.Vec3f(c * radius, s * radius, -2 * half_depth))
        normals.append(Gf.Vec3f(0, 0, -1))
        uvs.append(Gf.Vec2f(0.5 + 0.5 * c, 0.5 + 0.5 * s))

    for i in range(segments):
        face_counts.append(3)
        i_next = (i + 1) % segments
        face_indices.extend([ci, rs + i, rs + i_next])

    # Top cap (ceiling inside, +Z direction)
    ci2 = len(points)
    points.append(Gf.Vec3f(0, 0, 0))
    normals.append(Gf.Vec3f(0, 0, 1))
    uvs.append(Gf.Vec2f(0.5, 0.5))

    rs2 = len(points)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        c, s = math.cos(angle), math.sin(angle)
        points.append(Gf.Vec3f(c * radius, s * radius, 0))
        normals.append(Gf.Vec3f(0, 0, 1))
        uvs.append(Gf.Vec2f(0.5 + 0.5 * c, 0.5 + 0.5 * s))

    for i in range(segments):
        face_counts.append(3)
        i_next = (i + 1) % segments
        face_indices.extend([ci2, rs2 + i_next, rs2 + i])

    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation('vertex')
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
    mesh.CreateSubdivisionSchemeAttr('none')

    pv_api = UsdGeom.PrimvarsAPI(mesh)
    uv_pv = pv_api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv_pv.Set(Vt.Vec2fArray(uvs))

    return mesh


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

    # Circle panel
    radius = params['radius']
    depth = params['depth']
    segments = params.get('segments', 32)

    panel = _create_cylinder_mesh(stage, f'{root_prim_path}/panel', radius, depth / 2, segments)
    UsdShade.MaterialBindingAPI(panel.GetPrim()).Bind(mat)

    # Light (UsdLuxDiskLight) attached at emissive face (Z=-depth) facing -Z
    intensity = params['intensity']
    exposure = params['exposure']
    enable_shadow = params['enable_shadow']

    light = UsdLux.DiskLight.Define(stage, f'{root_prim_path}/light')
    light.CreateRadiusAttr(radius)
    light.CreateIntensityAttr(intensity)
    light.CreateExposureAttr(exposure)
    light.CreateColorAttr(Gf.Vec3f(*color))
    UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(0, 0, -depth))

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
        'filename': 'inside_circle_light.usda',
        'prim_name': 'inside_circle_light',
        'radius': 0.1,
        'depth': 0.002,
        'segments': 32,
        'color': [1.0, 0.95, 0.9],
        'intensity': 5000,
        'exposure': 0.0,
        'enable_shadow': True,
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
