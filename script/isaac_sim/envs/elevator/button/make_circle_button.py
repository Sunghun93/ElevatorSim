"""Circle button geometry builder.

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


def _create_circle_cylinder(stage, prim_path, radius, height, axis='Y', segments=32):
    from pxr import UsdGeom, Gf, Sdf

    mesh = UsdGeom.Mesh.Define(stage, prim_path)

    points = []
    normals = []
    uvs = []
    face_vertex_indices = []
    face_vertex_counts = []

    half_h = height / 2.0

    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        if axis == 'Y':
            points.append(Gf.Vec3f(radius * cos_a, -half_h, radius * sin_a))
            points.append(Gf.Vec3f(radius * cos_a,  half_h, radius * sin_a))
        elif axis == 'Z':
            points.append(Gf.Vec3f(radius * cos_a, radius * sin_a, -half_h))
            points.append(Gf.Vec3f(radius * cos_a, radius * sin_a,  half_h))

    if axis == 'Y':
        points.append(Gf.Vec3f(0, -half_h, 0))
        points.append(Gf.Vec3f(0,  half_h, 0))
    elif axis == 'Z':
        points.append(Gf.Vec3f(0, 0, -half_h))
        points.append(Gf.Vec3f(0, 0,  half_h))

    bottom_center = segments * 2
    top_center = segments * 2 + 1

    for i in range(segments):
        next_i = (i + 1) % segments
        i0 = i * 2
        i1 = next_i * 2
        i2 = next_i * 2 + 1
        i3 = i * 2 + 1

        face_vertex_indices.extend([i0, i1, i2, i3])
        face_vertex_counts.append(4)

        u0 = i / segments
        u1 = (i + 1) / segments
        uvs.extend([
            Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
            Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1)
        ])

        angle0 = 2.0 * math.pi * i / segments
        angle1 = 2.0 * math.pi * next_i / segments
        if axis == 'Y':
            n0 = Gf.Vec3f(math.cos(angle0), 0, math.sin(angle0))
            n1 = Gf.Vec3f(math.cos(angle1), 0, math.sin(angle1))
        elif axis == 'Z':
            n0 = Gf.Vec3f(math.cos(angle0), math.sin(angle0), 0)
            n1 = Gf.Vec3f(math.cos(angle1), math.sin(angle1), 0)
        normals.extend([n0, n1, n1, n0])

    for i in range(segments):
        next_i = (i + 1) % segments
        face_vertex_indices.extend([bottom_center, i * 2, next_i * 2])
        face_vertex_counts.append(3)

        angle0 = 2.0 * math.pi * i / segments
        angle1 = 2.0 * math.pi * next_i / segments
        uvs.extend([
            Gf.Vec2f(0.5, 0.5),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle0), 0.5 + 0.5 * math.sin(angle0)),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle1), 0.5 + 0.5 * math.sin(angle1))
        ])
        if axis == 'Y':
            normals.extend([Gf.Vec3f(0, -1, 0)] * 3)
        elif axis == 'Z':
            normals.extend([Gf.Vec3f(0, 0, -1)] * 3)

    for i in range(segments):
        next_i = (i + 1) % segments
        face_vertex_indices.extend([top_center, next_i * 2 + 1, i * 2 + 1])
        face_vertex_counts.append(3)

        angle0 = 2.0 * math.pi * i / segments
        angle1 = 2.0 * math.pi * next_i / segments
        uvs.extend([
            Gf.Vec2f(0.5, 0.5),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle1), 0.5 + 0.5 * math.sin(angle1)),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle0), 0.5 + 0.5 * math.sin(angle0))
        ])
        if axis == 'Y':
            normals.extend([Gf.Vec3f(0, 1, 0)] * 3)
        elif axis == 'Z':
            normals.extend([Gf.Vec3f(0, 0, 1)] * 3)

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


def _create_rect_ring_circle_hole(stage, prim_path, outer_w, outer_h, inner_radius, depth,
                                  axis='Y', corner_radius=0.0, corner_segments=8, hole_segments=32):
    from pxr import UsdGeom, Gf, Sdf

    mesh = UsdGeom.Mesh.Define(stage, prim_path)

    half_w = outer_w / 2.0
    half_h = outer_h / 2.0
    half_d = depth / 2.0

    cr = min(corner_radius, min(half_w, half_h))
    outer_outline = []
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
                outer_outline.append((x, z))
    else:
        outer_outline = [
            (half_w, half_h), (-half_w, half_h),
            (-half_w, -half_h), (half_w, -half_h),
        ]

    inner_outline = []
    for i in range(hole_segments):
        angle = 2.0 * math.pi * i / hole_segments
        x = inner_radius * math.cos(angle)
        z = inner_radius * math.sin(angle)
        inner_outline.append((x, z))

    num_outer = len(outer_outline)
    num_inner = len(inner_outline)

    num_pts = max(num_outer, num_inner)

    def resample(outline, target_count):
        n = len(outline)
        if n == target_count:
            return outline

        result = []
        for i in range(target_count):
            t = i / target_count * n
            idx = int(t)
            frac = t - idx
            p1 = outline[idx % n]
            p2 = outline[(idx + 1) % n]
            x = p1[0] + frac * (p2[0] - p1[0])
            z = p1[1] + frac * (p2[1] - p1[1])
            result.append((x, z))
        return result

    outer_outline = resample(outer_outline, num_pts)
    inner_outline = resample(inner_outline, num_pts)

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

        ix1, iz1 = inner_outline[i]
        ix2, iz2 = inner_outline[next_i]
        dx_in, dz_in = ix2 - ix1, iz2 - iz1
        length_in = math.sqrt(dx_in * dx_in + dz_in * dz_in)
        if length_in > 0:
            n_in = Gf.Vec3f(-dz_in / length_in, 0, dx_in / length_in)
        else:
            n_in = Gf.Vec3f(-1, 0, 0)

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

    half_outer = min(bezel['outer_w'], bezel['outer_h']) / 2.0
    if bezel['inner_r'] >= half_outer:
        raise ValueError(
            f"circle button bezel: inner_r ({bezel['inner_r']}) must be smaller "
            f"than half of outer (outer_w/2={bezel['outer_w']/2}, "
            f"outer_h/2={bezel['outer_h']/2}). "
            f"Got inner_r >= {half_outer}, which inverts the mesh and makes the "
            f"bezel render as a circle instead of a rectangle. "
            f"Either reduce inner_r or enlarge outer_w/outer_h.")

    bezel_mesh = _create_rect_ring_circle_hole(stage, f'/{prim_name}/bezel',
                                               outer_w=bezel['outer_w'],
                                               outer_h=bezel['outer_h'],
                                               inner_radius=bezel['inner_r'],
                                               depth=bezel['depth'],
                                               corner_radius=bezel.get('corner_r', 0.0),
                                               corner_segments=8,
                                               hole_segments=32)
    bezel_y = wall_gap + bezel['depth'] / 2
    UsdGeom.Xformable(bezel_mesh).AddTranslateOp().Set(Gf.Vec3d(0, bezel_y, 0))
    UsdPhysics.CollisionAPI.Apply(bezel_mesh.GetPrim())

    body_segments = 32
    body_mesh = _create_circle_cylinder(stage, f'/{prim_name}/body',
                                        radius=body['radius'],
                                        height=body['height'],
                                        axis='Y', segments=body_segments)
    body_y = wall_gap + bezel['depth'] / 2
    UsdGeom.Xformable(body_mesh).AddTranslateOp().Set(Gf.Vec3d(0, body_y, 0))
    UsdPhysics.CollisionAPI.Apply(body_mesh.GetPrim())

    # body 를 정적 bezel 앵커에 PrismaticJoint + 복원 스프링으로 물리화(누름 감지용).
    reverse_button_facing(body_mesh.GetPrim(), bezel_mesh.GetPrim())
    apply_press_physics(body_mesh.GetPrim(), bezel_mesh.GetPrim(),
                        press_depth=press_depth, press_stiffness=press_stiffness)

    # symbol = body 윗면(+Y 캡)의 GeomSubset (decal 폐지, A2/KINEMATIC_CABIN_PLAN §2).
    # _create_circle_cylinder 면 순서: 측면 seg개 → −Y 캡 seg개 → +Y 캡 seg개.
    # +Y 캡(윗면)만 subset 으로 잡으면 옆면 번짐 없이 캡 원형 UV 에 symbol 텍스처가 매핑된다.
    # material 은 런타임(ButtonController)이 role/floor 별로 이 subset 에 바인딩(LED on/off).
    _add_symbol_subset(stage, body_mesh, body_segments)

    stage.Save()
    return out_path


def _add_symbol_subset(stage, body_mesh, segments):
    """body +Y 캡 면들을 materialBind GeomSubset 'symbol' 으로 묶고 바인딩 가능 상태로 둔다."""
    from pxr import UsdGeom, UsdShade, Vt

    top_cap_faces = list(range(2 * segments, 3 * segments))
    symbol_subset = UsdGeom.Subset.CreateGeomSubset(
        body_mesh, "symbol", UsdGeom.Tokens.face,
        Vt.IntArray(top_cap_faces), "materialBind")
    # 런타임 바인딩 대상이 되도록 MaterialBindingAPI 적용(빌드 시 material 미지정).
    UsdShade.MaterialBindingAPI.Apply(symbol_subset.GetPrim())
    return symbol_subset


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/button')
    standalone_spec = {'button': {'common': {'wall_gap': 0.005, 'press_depth': 0.002}}}
    standalone_params = {
        'filename': 'circle_btn.usda',
        'prim_name': 'circle_btn',
        'bezel': {'outer_w': 0.050, 'outer_h': 0.050, 'inner_r': 0.0205, 'depth': 0.003, 'corner_r': 0.0},
        'body':  {'radius': 0.02, 'height': 0.01},
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved geometry to {out_path}")
    app.close()
