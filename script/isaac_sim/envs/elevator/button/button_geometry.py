"""Mesh construction shared by the elevator button builders.

Buttons lie in the XZ plane. Body faces are authored as sides, back cap,
then front cap; the runtime binds its symbol material to that final group.
"""
import math

from button_press_physics import apply_press_physics, reverse_button_facing


def rounded_outline(width, height_z, corner_radius, corner_segments):
    half_w = width / 2.0
    half_h = height_z / 2.0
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

    return outline


def _set_mesh_data(mesh, points, face_vertex_indices, face_vertex_counts, normals, uvs):
    from pxr import UsdGeom, Sdf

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


def create_body(stage, prim_path, outline, width, height_z, depth):
    from pxr import UsdGeom, Gf

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    half_d = depth / 2.0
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
        length = edge_lengths[i]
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

    _set_mesh_data(mesh, points, face_vertex_indices, face_vertex_counts, normals, uvs)
    # num_outline 도 반환: 면 순서 [측면 N · 뒷면(−Y) N · 앞면(+Y) N] → +Y 앞면 = range(2N,3N).
    return mesh, num_outline


def create_bezel(stage, prim_path, outer_outline, inner_outline, depth, *, circular_bore=False):
    from pxr import UsdGeom, Gf

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    half_d = depth / 2.0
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
        if circular_bore:
            # The round bore does not follow the rectangular outer contour.
            ix1, iz1 = inner_outline[i]
            ix2, iz2 = inner_outline[next_i]
            dx_in, dz_in = ix2 - ix1, iz2 - iz1
            inner_length = math.sqrt(dx_in * dx_in + dz_in * dz_in)
            if inner_length:
                n_in = Gf.Vec3f(-dz_in / inner_length, 0, dx_in / inner_length)
            else:
                n_in = Gf.Vec3f(-1, 0, 0)
        else:
            n_in = Gf.Vec3f(-n_out[0], 0, -n_out[2])

        faces = (
            ((o_b, no_b, no_f, o_f), n_out),
            ((i_f, ni_f, ni_b, i_b), n_in),
            ((o_f, no_f, ni_f, i_f), Gf.Vec3f(0, 1, 0)),
            ((i_b, ni_b, no_b, o_b), Gf.Vec3f(0, -1, 0)),
        )
        quad_uvs = (Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
                    Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1))
        for indices, normal in faces:
            face_vertex_indices.extend(indices)
            face_vertex_counts.append(4)
            normals.extend([normal] * 4)
            uvs.extend(quad_uvs)

    _set_mesh_data(mesh, points, face_vertex_indices, face_vertex_counts, normals, uvs)
    return mesh


def create_rounded_body(stage, prim_path, width, height_z, depth,
                        corner_radius=0.0, corner_segments=8):
    outline = rounded_outline(width, height_z, corner_radius, corner_segments)
    return create_body(stage, prim_path, outline, width, height_z, depth)


def create_rounded_bezel(stage, prim_path, outer_w, outer_h, inner_w, inner_h, depth,
                         corner_radius=0.0, corner_segments=8):
    inner_radius = corner_radius * (inner_w / outer_w) if corner_radius > 0 else 0
    outer = rounded_outline(outer_w, outer_h, corner_radius, corner_segments)
    inner = rounded_outline(inner_w, inner_h, inner_radius, corner_segments)
    return create_bezel(stage, prim_path, outer, inner, depth)


def create_button_stage(out_path, prim_name):
    from pxr import Usd, UsdGeom

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'/{prim_name}/looks')
    return stage


def mount_button(body_mesh, bezel_mesh, outline_count, bezel_depth, common):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt

    center_y = common.get('wall_gap', 0.005) + bezel_depth / 2
    for mesh in (bezel_mesh, body_mesh):
        UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(0, center_y, 0))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    reverse_button_facing(body_mesh.GetPrim(), bezel_mesh.GetPrim())
    apply_press_physics(body_mesh.GetPrim(), bezel_mesh.GetPrim(),
                        press_depth=common.get('press_depth', 0.002),
                        press_stiffness=common.get('press_stiffness', 200.0))

    faces = list(range(2 * outline_count, 3 * outline_count))
    subset = UsdGeom.Subset.CreateGeomSubset(
        body_mesh, 'symbol', UsdGeom.Tokens.face, Vt.IntArray(faces), 'materialBind')
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
