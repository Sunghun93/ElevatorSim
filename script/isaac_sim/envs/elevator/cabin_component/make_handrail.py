"""Handrail geometry builder (bar + wall brackets).

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path

Structure:
    /handrail
    +- /looks/handrail_material
    +- /bar           (horizontal cylinder, X-axis)
    +- /bracket_1     (wall->bar cylinder, Y-axis)
    +- /bracket_2     (wall->bar cylinder, Y-axis)

Origin: wall attachment face center, bar height center
    X: bar length direction (center = 0)
    Y: away from wall (wall face = 0, +Y = protrude)
    Z: height (bar center = 0)
"""

from __future__ import annotations

import math
from pathlib import Path


def _create_cylinder_mesh(stage, path, radius, half_length, segments=32, axis='X'):
    from pxr import UsdGeom, Gf, Sdf, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)

    points = []
    normals = []
    uvs = []
    face_vertex_counts = []
    face_vertex_indices = []

    def make_point(length_val, cos_val, sin_val):
        if axis == 'X':
            return Gf.Vec3f(length_val, cos_val * radius, sin_val * radius)
        elif axis == 'Y':
            return Gf.Vec3f(cos_val * radius, length_val, sin_val * radius)
        else:
            return Gf.Vec3f(cos_val * radius, sin_val * radius, length_val)

    def make_normal(cos_val, sin_val):
        if axis == 'X':
            return Gf.Vec3f(0, cos_val, sin_val)
        elif axis == 'Y':
            return Gf.Vec3f(cos_val, 0, sin_val)
        else:
            return Gf.Vec3f(cos_val, sin_val, 0)

    def make_cap_normal(sign):
        if axis == 'X':
            return Gf.Vec3f(sign, 0, 0)
        elif axis == 'Y':
            return Gf.Vec3f(0, sign, 0)
        else:
            return Gf.Vec3f(0, 0, sign)

    # Side surface
    for i in range(segments + 1):
        angle = 2.0 * math.pi * i / segments
        c, s = math.cos(angle), math.sin(angle)
        u = i / segments
        points.append(make_point(-half_length, c, s))
        normals.append(make_normal(c, s))
        uvs.append(Gf.Vec2f(u, 0))
        points.append(make_point(half_length, c, s))
        normals.append(make_normal(c, s))
        uvs.append(Gf.Vec2f(u, 1))

    for i in range(segments):
        base = i * 2
        face_vertex_counts.append(4)
        face_vertex_indices.extend([base, base + 2, base + 3, base + 1])

    # Caps
    for sign, lv in [(-1, -half_length), (1, half_length)]:
        ci = len(points)
        points.append(make_point(lv, 0, 0))
        normals.append(make_cap_normal(sign))
        uvs.append(Gf.Vec2f(0.5, 0.5))
        rs = len(points)
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            c, s = math.cos(angle), math.sin(angle)
            points.append(make_point(lv, c, s))
            normals.append(make_cap_normal(sign))
            uvs.append(Gf.Vec2f(0.5 + 0.5 * c, 0.5 + 0.5 * s))
        for i in range(segments):
            face_vertex_counts.append(3)
            i_next = (i + 1) % segments
            if sign == -1:
                face_vertex_indices.extend([ci, rs + i_next, rs + i])
            else:
                face_vertex_indices.extend([ci, rs + i, rs + i_next])

    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation('vertex')
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_vertex_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_vertex_indices))
    mesh.CreateSubdivisionSchemeAttr('none')

    pv_api = UsdGeom.PrimvarsAPI(mesh)
    uv_pv = pv_api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv_pv.Set(Vt.Vec2fArray(uvs))

    return mesh


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, Gf, Sdf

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
    mat_path = f'{root_prim_path}/looks/handrail_material'
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f'{mat_path}/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mat_config['diffuse']))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(mat_config['roughness'])
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(mat_config['metallic'])
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')

    # Dimensions
    bar_radius = params['bar_w'] / 2.0
    bar_half = params['length'] / 2.0
    standoff = params['standoff']
    bracket_radius = params['bracket_w'] / 2.0
    bracket_count = params['bracket_count']
    bracket_inset = params['bracket_inset']

    # Main bar (X-axis)
    bar = _create_cylinder_mesh(stage, f'{root_prim_path}/bar', bar_radius, bar_half,
                                segments=32, axis='X')
    bar_xform = UsdGeom.Xformable(bar)
    bar_xform.AddTranslateOp().Set(Gf.Vec3d(0, standoff, 0))
    UsdShade.MaterialBindingAPI(bar.GetPrim()).Bind(mat)
    UsdPhysics.CollisionAPI.Apply(bar.GetPrim())

    # Brackets (Y-axis, wall->bar)
    bracket_half = standoff / 2.0

    if bracket_count == 1:
        bracket_positions = [0.0]
    elif bracket_count == 2:
        bracket_positions = [-(bar_half - bracket_inset), bar_half - bracket_inset]
    elif bracket_count >= 3:
        bracket_positions = []
        span = params['length'] - 2 * bracket_inset
        for i in range(bracket_count):
            x = -(bar_half - bracket_inset) + span * i / (bracket_count - 1)
            bracket_positions.append(x)

    for i, bx in enumerate(bracket_positions):
        bracket = _create_cylinder_mesh(stage, f'{root_prim_path}/bracket_{i+1}',
                                        bracket_radius, bracket_half,
                                        segments=32, axis='Y')
        bracket_xform = UsdGeom.Xformable(bracket)
        bracket_xform.AddTranslateOp().Set(Gf.Vec3d(bx, bracket_half, 0))
        UsdShade.MaterialBindingAPI(bracket.GetPrim()).Bind(mat)
        UsdPhysics.CollisionAPI.Apply(bracket.GetPrim())

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/cabin_component')
    standalone_spec = {}
    standalone_params = {
        'filename': 'handrail_back.usda',
        'prim_name': 'handrail',
        'bar_w': 0.035,
        'length': 2.0,
        'standoff': 0.05,
        'bracket_w': 0.020,
        'bracket_count': 3,
        'bracket_inset': 0.05,
        'material': {'diffuse': [0.75, 0.75, 0.75], 'roughness': 0.2, 'metallic': 1.0},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
