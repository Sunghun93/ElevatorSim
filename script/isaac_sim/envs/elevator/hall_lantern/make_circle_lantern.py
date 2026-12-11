"""Circle hall-lantern builder for integrated, surface, and single layouts.

The integrated layout fills the square cell corners around each round lens
with a frame-material bezel ring (``<dir>_bezel``) so the frame reads as a
solid plate with circular cutouts. Runtime prims stay ``<dir>_lantern``.
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys

_HALL_LANTERN_DIR = str(Path(__file__).resolve().parent)
if _HALL_LANTERN_DIR not in sys.path:
    sys.path.insert(0, _HALL_LANTERN_DIR)
from lantern_common import (
    active_directions,
    author_on_color,
    backplate_thickness,
    create_box,
    create_lens_material,
    create_structure_material,
    nonnegative,
    positive,
    validate_contract,
)


def _create_circle_cylinder(stage, prim_path: str, radius: float,
                            height: float, *, segments: int):
    """Author a Y-axis cylinder mesh while preserving the existing UV contract."""
    from pxr import Gf, Sdf, UsdGeom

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
        points.extend([
            Gf.Vec3f(radius * cos_a, -half_h, radius * sin_a),
            Gf.Vec3f(radius * cos_a, half_h, radius * sin_a),
        ])
    points.extend([Gf.Vec3f(0, -half_h, 0), Gf.Vec3f(0, half_h, 0)])
    bottom_center = segments * 2
    top_center = bottom_center + 1

    for i in range(segments):
        next_i = (i + 1) % segments
        i0 = i * 2
        i1 = next_i * 2
        face_vertex_indices.extend([i0, i1, i1 + 1, i0 + 1])
        face_vertex_counts.append(4)
        u0 = i / segments
        u1 = (i + 1) / segments
        uvs.extend([
            Gf.Vec2f(u0, 0), Gf.Vec2f(u1, 0),
            Gf.Vec2f(u1, 1), Gf.Vec2f(u0, 1),
        ])
        angle = 2.0 * math.pi * i / segments
        next_angle = 2.0 * math.pi * next_i / segments
        n0 = Gf.Vec3f(math.cos(angle), 0, math.sin(angle))
        n1 = Gf.Vec3f(math.cos(next_angle), 0, math.sin(next_angle))
        normals.extend([n0, n1, n1, n0])

    for i in range(segments):
        next_i = (i + 1) % segments
        angle0 = 2.0 * math.pi * i / segments
        angle1 = 2.0 * math.pi * next_i / segments
        face_vertex_indices.extend([bottom_center, i * 2, next_i * 2])
        face_vertex_counts.append(3)
        uvs.extend([
            Gf.Vec2f(0.5, 0.5),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle0),
                     0.5 + 0.5 * math.sin(angle0)),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle1),
                     0.5 + 0.5 * math.sin(angle1)),
        ])
        normals.extend([Gf.Vec3f(0, -1, 0)] * 3)

        face_vertex_indices.extend([top_center, next_i * 2 + 1, i * 2 + 1])
        face_vertex_counts.append(3)
        uvs.extend([
            Gf.Vec2f(0.5, 0.5),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle1),
                     0.5 + 0.5 * math.sin(angle1)),
            Gf.Vec2f(0.5 + 0.5 * math.cos(angle0),
                     0.5 + 0.5 * math.sin(angle0)),
        ])
        normals.extend([Gf.Vec3f(0, 1, 0)] * 3)

    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexIndicesAttr(face_vertex_indices)
    mesh.CreateFaceVertexCountsAttr(face_vertex_counts)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation('faceVarying')
    mesh.CreateSubdivisionSchemeAttr('none')
    primvars = UsdGeom.PrimvarsAPI(mesh)
    primvars.CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray,
        UsdGeom.Tokens.faceVarying).Set(uvs)
    return mesh


def _square_ring_geometry(hole_radius: float, cell_half: float, height: float,
                          segments: int) -> dict:
    """Pure geometry of a square plate (side ``2 * cell_half``) with a round hole.

    Returns plain tuples so the contract is testable on the host without
    ``pxr``. Faces: front (+Y), back (-Y) and the inner cylindrical wall
    (normals toward the axis). The outer square sides are omitted because the
    integrated frame boxes cover them. Vertex angles are the lens ``segments``
    plus the four diagonal corner angles, so the square corners are filled
    exactly regardless of ``segments``.
    """
    if not all(math.isfinite(value) and value > 0.0
               for value in (hole_radius, cell_half, height)):
        raise ValueError('square ring dimensions must be finite and positive')
    if hole_radius > cell_half:
        raise ValueError(
            f'square ring hole radius {hole_radius!r} exceeds cell half '
            f'{cell_half!r}')
    if segments < 3:
        raise ValueError('square ring segments must be at least 3')

    turns = sorted(
        {Fraction(index, segments) for index in range(segments)}
        | {Fraction(2 * corner + 1, 8) for corner in range(4)})
    half_h = height / 2.0
    points = []
    radial = []
    for turn in turns:
        angle = 2.0 * math.pi * float(turn)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        reach = cell_half / max(abs(cos_a), abs(sin_a))
        points.extend([
            (hole_radius * cos_a, -half_h, hole_radius * sin_a),   # inner bottom
            (hole_radius * cos_a, half_h, hole_radius * sin_a),    # inner top
            (reach * cos_a, -half_h, reach * sin_a),               # outer bottom
            (reach * cos_a, half_h, reach * sin_a),                # outer top
        ])
        radial.append((cos_a, sin_a))

    def plane_uv(point):
        return (point[0] / (2.0 * cell_half) + 0.5,
                point[2] / (2.0 * cell_half) + 0.5)

    face_vertex_indices = []
    face_vertex_counts = []
    normals = []
    uvs = []
    count = len(turns)
    for index in range(count):
        next_index = (index + 1) % count
        inner_b, inner_t, outer_b, outer_t = (
            4 * index + offset for offset in range(4))
        next_inner_b, next_inner_t, next_outer_b, next_outer_t = (
            4 * next_index + offset for offset in range(4))

        # Front (+Y): right-hand rule on this order yields +Y.
        front = (inner_t, next_inner_t, next_outer_t, outer_t)
        face_vertex_indices.extend(front)
        face_vertex_counts.append(4)
        normals.extend([(0.0, 1.0, 0.0)] * 4)
        uvs.extend(plane_uv(points[vertex]) for vertex in front)

        # Back (-Y): reversed order.
        back = (inner_b, outer_b, next_outer_b, next_inner_b)
        face_vertex_indices.extend(back)
        face_vertex_counts.append(4)
        normals.extend([(0.0, -1.0, 0.0)] * 4)
        uvs.extend(plane_uv(points[vertex]) for vertex in back)

        # Inner wall facing the lens axis (-radial).
        wall = (inner_b, next_inner_b, next_inner_t, inner_t)
        face_vertex_indices.extend(wall)
        face_vertex_counts.append(4)
        cos_a, sin_a = radial[index]
        cos_n, sin_n = radial[next_index]
        normals.extend([
            (-cos_a, 0.0, -sin_a), (-cos_n, 0.0, -sin_n),
            (-cos_n, 0.0, -sin_n), (-cos_a, 0.0, -sin_a),
        ])
        u_index = float(turns[index])
        u_next = float(turns[next_index]) if next_index else 1.0
        uvs.extend([(u_index, 0.0), (u_next, 0.0), (u_next, 1.0), (u_index, 1.0)])

    return {
        'points': tuple(points),
        'face_vertex_counts': tuple(face_vertex_counts),
        'face_vertex_indices': tuple(face_vertex_indices),
        'normals': tuple(normals),
        'uvs': tuple(uvs),
    }


def _create_square_ring(stage, prim_path: str, hole_radius: float,
                        cell_half: float, height: float, *, segments: int):
    """Author the bezel ring mesh that fills a square cell around a round lens."""
    from pxr import Gf, Sdf, UsdGeom

    geometry = _square_ring_geometry(hole_radius, cell_half, height, segments)
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in geometry['points']])
    mesh.CreateFaceVertexIndicesAttr(list(geometry['face_vertex_indices']))
    mesh.CreateFaceVertexCountsAttr(list(geometry['face_vertex_counts']))
    mesh.CreateNormalsAttr([Gf.Vec3f(*normal) for normal in geometry['normals']])
    mesh.SetNormalsInterpolation('faceVarying')
    mesh.CreateSubdivisionSchemeAttr('none')
    primvars = UsdGeom.PrimvarsAPI(mesh)
    primvars.CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray,
        UsdGeom.Tokens.faceVarying).Set(
            [Gf.Vec2f(*uv) for uv in geometry['uvs']])
    return mesh


def _validate(spec: dict, params: dict, variant: str | None) -> dict:
    layout, direction = validate_contract(params, 'circle', variant)
    location = f'hall_lantern.circle.{layout}'
    bp_t = backplate_thickness(spec)
    radius = positive(params, 'lens_radius', location)
    diameter = 2.0 * radius
    try:
        segments = int(params.get('lens_segments', 32))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{location}.lens_segments must be an integer') from exc
    if segments < 3:
        raise ValueError(f'{location}.lens_segments must be at least 3')

    if layout == 'surface':
        width = positive(params, 'backplate_w', location)
        height = positive(params, 'backplate_h', location)
        lens_depth = positive(params, 'lens_depth', location)
        frame_depth = None
    else:
        width = positive(params, 'frame_w', location)
        height = positive(params, 'frame_h', location)
        frame_depth = positive(params, 'frame_depth', location)
        if frame_depth <= bp_t:
            raise ValueError(
                f'{location}.frame_depth must exceed backplate thickness')
        lens_depth = frame_depth - bp_t

    if diameter >= width:
        raise ValueError(f'{location} lens diameter must be smaller than width')
    gap = 0.0
    if layout in {'integrated', 'surface'}:
        gap = nonnegative(params, 'lens_gap', location)
        if 2.0 * diameter + gap > height:
            raise ValueError(f'{location} dual lenses do not fit the outer height')
    elif diameter >= height:
        raise ValueError(f'{location} lens diameter must be smaller than frame_h')

    return {
        'layout': layout,
        'direction': direction,
        'width': width,
        'height': height,
        'frame_depth': frame_depth,
        'lens_depth': lens_depth,
        'backplate_t': bp_t,
        'radius': radius,
        'diameter': diameter,
        'gap': gap,
        'segments': segments,
    }


def build(spec: dict, params: dict, out_path: Path,
          variant: str | None = None) -> Path:
    from pxr import Gf, Usd, UsdGeom, UsdShade

    values = _validate(spec, params, variant)
    layout = values['layout']
    direction = values['direction']
    width = values['width']
    height = values['height']
    bp_t = values['backplate_t']

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/hall_lantern')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, '/hall_lantern/looks')

    structure_mat = create_structure_material(stage, layout)
    lens_materials = {
        item: create_lens_material(stage, item)
        for item in active_directions(direction)
    }
    backing_name = 'panel' if layout == 'single' else 'back_plate'
    create_box(
        stage,
        f'/hall_lantern/{backing_name}',
        translate=(0.0, bp_t / 2.0, 0.0),
        scale=(width, bp_t, height),
        material=structure_mat,
    )

    if layout == 'integrated':
        lens_span_h = 2.0 * values['diameter'] + values['gap']
        border_x = (width - values['diameter']) / 2.0
        border_z = (height - lens_span_h) / 2.0
        frame_depth = values['frame_depth']
        for name, x, z, sx, sz in (
            ('frame_top', 0.0, height / 2.0 - border_z / 2.0,
             width, border_z),
            ('frame_bottom', 0.0, -(height / 2.0 - border_z / 2.0),
             width, border_z),
            ('frame_left', -(width / 2.0 - border_x / 2.0), 0.0,
             border_x, lens_span_h),
            ('frame_right', width / 2.0 - border_x / 2.0, 0.0,
             border_x, lens_span_h),
        ):
            create_box(
                stage,
                f'/hall_lantern/{name}',
                translate=(x, frame_depth / 2.0, z),
                scale=(sx, frame_depth, sz),
                material=structure_mat,
            )
        if values['gap'] > 0.0:
            create_box(
                stage,
                '/hall_lantern/divider',
                translate=(0.0, frame_depth / 2.0, 0.0),
                scale=(values['diameter'], frame_depth, values['gap']),
                material=structure_mat,
            )

    if layout in {'integrated', 'surface'}:
        center_z = values['radius'] + values['gap'] / 2.0
        lens_z = {'up': center_z, 'down': -center_z}
    else:
        lens_z = {direction: 0.0}
    lens_y = bp_t + values['lens_depth'] / 2.0

    for item in active_directions(direction):
        mesh = _create_circle_cylinder(
            stage,
            f'/hall_lantern/{item}_lantern',
            values['radius'],
            values['lens_depth'],
            segments=values['segments'],
        )
        UsdGeom.Xformable(mesh).AddTranslateOp().Set(
            Gf.Vec3d(0.0, lens_y, lens_z[item]))
        UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(lens_materials[item])
        author_on_color(mesh.GetPrim(), spec, item)

        if layout == 'integrated':
            # Fill the square cell corners around the round lens so the frame
            # reads as a solid plate with a circular cutout. Same Y span as the
            # lens, so the ring front stays flush with the frame front.
            bezel = _create_square_ring(
                stage,
                f'/hall_lantern/{item}_bezel',
                values['radius'],
                values['diameter'] / 2.0,
                values['lens_depth'],
                segments=values['segments'],
            )
            UsdGeom.Xformable(bezel).AddTranslateOp().Set(
                Gf.Vec3d(0.0, lens_y, lens_z[item]))
            UsdShade.MaterialBindingAPI(bezel.GetPrim()).Bind(structure_mat)

    stage.Save()
    return out_path


if __name__ == '__main__':
    raise SystemExit(
        'Use build_elevator.py so shape/layout/direction and colors are '
        'validated before authoring USD.')
