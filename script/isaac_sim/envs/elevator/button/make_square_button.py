"""Square button geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# button_press_physics 는 같은 디렉토리의 standalone 모듈 — 빌더가 importlib 로 독립 로드(패키지 아님)
# 되므로 sys.path 보강 후 import. pxr 은 헬퍼 내부에서 lazy import 되어 본 import 는 부팅 영향 없음.
_BUTTON_DIR = str(Path(__file__).resolve().parent)
if _BUTTON_DIR not in sys.path:
    sys.path.insert(0, _BUTTON_DIR)
from button_press_physics import apply_press_physics, reverse_button_facing


def _create_rounded_rect(stage, prim_path, width, height_z, depth,
                         corner_radius=0.0, corner_segments=8):
    from pxr import UsdGeom, Gf, Sdf

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    half_w = width / 2.0
    half_h = height_z / 2.0
    half_d = depth / 2.0
    max_r = min(half_w, half_h)
    cr = min(corner_radius, max_r)

    outline = []
    if cr > 0:
        corners = [
            (half_w - cr,  half_h - cr,  0),
            (-half_w + cr, half_h - cr,  math.pi / 2),
            (-half_w + cr, -half_h + cr, math.pi),
            (half_w - cr,  -half_h + cr, math.pi * 1.5),
        ]
        for cx, cz, start_angle in corners:
            for j in range(corner_segments + 1):
                angle = start_angle + (math.pi / 2) * j / corner_segments
                x = cx + cr * math.cos(angle)
                z = cz + cr * math.sin(angle)
                outline.append((x, z))
    else:
        outline = [
            (half_w, half_h), (-half_w, half_h),
            (-half_w, -half_h), (half_w, -half_h),
        ]

    num_outline = len(outline)
    points = []
    for x, z in outline:
        points.append(Gf.Vec3f(x, -half_d, z))
        points.append(Gf.Vec3f(x,  half_d, z))
    points.append(Gf.Vec3f(0, -half_d, 0))
    points.append(Gf.Vec3f(0,  half_d, 0))

    back_center = num_outline * 2
    front_center = num_outline * 2 + 1

    normals = []
    uvs = []
    face_vertex_indices = []
    face_vertex_counts = []

    perimeter = 0.0
    edge_lengths = []
    for i in range(num_outline):
        next_i = (i + 1) % num_outline
        dx = outline[next_i][0] - outline[i][0]
        dz = outline[next_i][1] - outline[i][1]
        length = math.sqrt(dx * dx + dz * dz)
        edge_lengths.append(length)
        perimeter += length

    cumulative = 0.0
    for i in range(num_outline):
        next_i = (i + 1) % num_outline
        i_b = i * 2
        i_f = i * 2 + 1
        ni_b = next_i * 2
        ni_f = next_i * 2 + 1

        face_vertex_indices.extend([i_b, ni_b, ni_f, i_f])
        face_vertex_counts.append(4)

        dx = outline[next_i][0] - outline[i][0]
        dz = outline[next_i][1] - outline[i][1]
        length = math.sqrt(dx * dx + dz * dz)
        if length > 0:
            nx = dz / length
            nz = -dx / length
        else:
            nx, nz = 1, 0
        n = Gf.Vec3f(nx, 0, nz)
        normals.extend([n, n, n, n])

        u0 = cumulative / perimeter
        u1 = (cumulative + edge_lengths[i]) / perimeter
        uvs.extend([
            Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
            Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1),
        ])
        cumulative += edge_lengths[i]

    for i in range(num_outline):
        next_i = (i + 1) % num_outline
        face_vertex_indices.extend([back_center, i * 2, next_i * 2])
        face_vertex_counts.append(3)
        normals.extend([Gf.Vec3f(0, -1, 0)] * 3)
        ox, oz = outline[i]
        nox, noz = outline[next_i]
        uvs.extend([
            Gf.Vec2f(0.5, 0.5),
            Gf.Vec2f(0.5 + ox / width, 0.5 + oz / height_z),
            Gf.Vec2f(0.5 + nox / width, 0.5 + noz / height_z),
        ])

    for i in range(num_outline):
        next_i = (i + 1) % num_outline
        face_vertex_indices.extend([front_center, next_i * 2 + 1, i * 2 + 1])
        face_vertex_counts.append(3)
        normals.extend([Gf.Vec3f(0, 1, 0)] * 3)
        ox, oz = outline[i]
        nox, noz = outline[next_i]
        uvs.extend([
            Gf.Vec2f(0.5, 0.5),
            Gf.Vec2f(0.5 + nox / width, 0.5 + noz / height_z),
            Gf.Vec2f(0.5 + ox / width, 0.5 + oz / height_z),
        ])

    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexIndicesAttr(face_vertex_indices)
    mesh.CreateFaceVertexCountsAttr(face_vertex_counts)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation('faceVarying')
    mesh.CreateSubdivisionSchemeAttr('none')

    primvars_api = UsdGeom.PrimvarsAPI(mesh)
    uv_primvar = primvars_api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying)
    uv_primvar.Set(uvs)
    # num_outline 도 반환: 면 순서 [측면 N · 뒷면(−Y) N · 앞면(+Y) N] → +Y 앞면 = range(2N,3N).
    return mesh, num_outline


def _add_symbol_subset(stage, body_mesh, num_outline):
    """body +Y 앞면(front cap) 면들을 materialBind GeomSubset 'symbol' 으로 묶어 둔다(decal 폐지).
    면 순서: 측면 N → −Y 뒷면 N → +Y 앞면 N → 앞면 = range(2N, 3N). 런타임 LED 바인딩 대상."""
    from pxr import UsdGeom, UsdShade, Vt

    front_cap_faces = list(range(2 * num_outline, 3 * num_outline))
    symbol_subset = UsdGeom.Subset.CreateGeomSubset(
        body_mesh, "symbol", UsdGeom.Tokens.face,
        Vt.IntArray(front_cap_faces), "materialBind")
    UsdShade.MaterialBindingAPI.Apply(symbol_subset.GetPrim())
    return symbol_subset


def _create_rect_ring(stage, prim_path, outer_w, outer_h, inner_w, inner_h, depth,
                      corner_radius=0.0, corner_segments=8):
    from pxr import UsdGeom, Gf, Sdf

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    half_d = depth / 2.0

    def make_outline(w, h, cr, segs):
        half_w = w / 2.0
        half_h = h / 2.0
        max_r = min(half_w, half_h)
        cr = min(cr, max_r)
        outline = []
        if cr > 0:
            corners = [
                (half_w - cr,  half_h - cr,  0),
                (-half_w + cr, half_h - cr,  math.pi / 2),
                (-half_w + cr, -half_h + cr, math.pi),
                (half_w - cr,  -half_h + cr, math.pi * 1.5),
            ]
            for cx, cz, start_angle in corners:
                for j in range(segs + 1):
                    angle = start_angle + (math.pi / 2) * j / segs
                    x = cx + cr * math.cos(angle)
                    z = cz + cr * math.sin(angle)
                    outline.append((x, z))
        else:
            outline = [
                (half_w, half_h), (-half_w, half_h),
                (-half_w, -half_h), (half_w, -half_h),
            ]
        return outline

    inner_cr = corner_radius * (inner_w / outer_w) if corner_radius > 0 else 0
    outer_outline = make_outline(outer_w, outer_h, corner_radius, corner_segments)
    inner_outline = make_outline(inner_w, inner_h, inner_cr, corner_segments)
    num_pts = len(outer_outline)

    points = []
    for i in range(num_pts):
        ox, oz = outer_outline[i]
        ix, iz = inner_outline[i]
        points.append(Gf.Vec3f(ox, -half_d, oz))
        points.append(Gf.Vec3f(ox,  half_d, oz))
        points.append(Gf.Vec3f(ix, -half_d, iz))
        points.append(Gf.Vec3f(ix,  half_d, iz))

    normals = []
    uvs = []
    face_vertex_indices = []
    face_vertex_counts = []

    for i in range(num_pts):
        next_i = (i + 1) % num_pts
        o_b = i * 4
        o_f = i * 4 + 1
        i_b = i * 4 + 2
        i_f = i * 4 + 3
        no_b = next_i * 4
        no_f = next_i * 4 + 1
        ni_b = next_i * 4 + 2
        ni_f = next_i * 4 + 3

        u0 = i / num_pts
        u1 = (i + 1) / num_pts

        ox1, oz1 = outer_outline[i]
        ox2, oz2 = outer_outline[next_i]
        dx, dz = ox2 - ox1, oz2 - oz1
        length = math.sqrt(dx * dx + dz * dz)
        if length > 0:
            n_out = Gf.Vec3f(dz / length, 0, -dx / length)
        else:
            n_out = Gf.Vec3f(1, 0, 0)
        n_in = Gf.Vec3f(-n_out[0], 0, -n_out[2])

        face_vertex_indices.extend([o_b, no_b, no_f, o_f])
        face_vertex_counts.append(4)
        normals.extend([n_out, n_out, n_out, n_out])
        uvs.extend([Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
                    Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1)])

        face_vertex_indices.extend([i_f, ni_f, ni_b, i_b])
        face_vertex_counts.append(4)
        normals.extend([n_in, n_in, n_in, n_in])
        uvs.extend([Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
                    Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1)])

        face_vertex_indices.extend([o_f, no_f, ni_f, i_f])
        face_vertex_counts.append(4)
        normals.extend([Gf.Vec3f(0, 1, 0)] * 4)
        uvs.extend([Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
                    Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1)])

        face_vertex_indices.extend([i_b, ni_b, no_b, o_b])
        face_vertex_counts.append(4)
        normals.extend([Gf.Vec3f(0, -1, 0)] * 4)
        uvs.extend([Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
                    Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1)])

    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexIndicesAttr(face_vertex_indices)
    mesh.CreateFaceVertexCountsAttr(face_vertex_counts)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation('faceVarying')
    mesh.CreateSubdivisionSchemeAttr('none')

    primvars_api = UsdGeom.PrimvarsAPI(mesh)
    uv_primvar = primvars_api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying)
    uv_primvar.Set(uvs)
    return mesh


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, Gf, UsdPhysics

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prim_name = params['prim_name']
    body = params['body']
    bezel = params['bezel']
    common = (spec.get('button') or {}).get('common', {})
    wall_gap = common.get('wall_gap', 0.005)
    press_depth = common.get('press_depth', 0.002)
    press_stiffness = common.get('press_stiffness', 200.0)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'/{prim_name}/looks')

    if bezel['inner_size'] >= bezel['outer_size']:
        raise ValueError(
            f"square button bezel: inner_size ({bezel['inner_size']}) must be "
            f"smaller than outer_size ({bezel['outer_size']}). "
            f"Enlarge outer_size or reduce inner_size.")

    bezel_mesh = _create_rect_ring(stage, f'/{prim_name}/bezel',
                                   outer_w=bezel['outer_size'],
                                   outer_h=bezel['outer_size'],
                                   inner_w=bezel['inner_size'],
                                   inner_h=bezel['inner_size'],
                                   depth=bezel['depth'],
                                   corner_radius=bezel.get('corner_r', 0.0),
                                   corner_segments=8)
    bezel_y = wall_gap + bezel['depth'] / 2
    UsdGeom.Xformable(bezel_mesh).AddTranslateOp().Set(Gf.Vec3d(0, bezel_y, 0))
    UsdPhysics.CollisionAPI.Apply(bezel_mesh.GetPrim())

    body_mesh, body_outline_count = _create_rounded_rect(
        stage, f'/{prim_name}/body',
        width=body['size'],
        height_z=body['size'],
        depth=body['depth'],
        corner_radius=body.get('corner_r', 0.0),
        corner_segments=8)
    body_y = wall_gap + bezel['depth'] / 2
    UsdGeom.Xformable(body_mesh).AddTranslateOp().Set(Gf.Vec3d(0, body_y, 0))
    UsdPhysics.CollisionAPI.Apply(body_mesh.GetPrim())

    # body 를 정적 bezel 앵커에 PrismaticJoint + 복원 스프링으로 물리화(누름 감지용).
    reverse_button_facing(body_mesh.GetPrim(), bezel_mesh.GetPrim())
    apply_press_physics(body_mesh.GetPrim(), bezel_mesh.GetPrim(),
                        press_depth=press_depth, press_stiffness=press_stiffness)

    # symbol = body +Y 앞면의 GeomSubset (decal 폐지, circle/rectangle 과 동일 방식 / 평탄화 호환).
    _add_symbol_subset(stage, body_mesh, body_outline_count)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/button')
    standalone_spec = {'button': {'common': {'wall_gap': 0.005, 'press_depth': 0.002}}}
    standalone_params = {
        'filename': 'square_btn.usda',
        'prim_name': 'square_btn',
        'body':  {'size': 0.03, 'depth': 0.01, 'corner_r': 0.004},
        'bezel': {'outer_size': 0.050, 'inner_size': 0.031, 'depth': 0.003, 'corner_r': 0.0},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
