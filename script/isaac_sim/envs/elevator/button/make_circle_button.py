"""Circle button geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_BUTTON_DIR = str(Path(__file__).resolve().parent)
if _BUTTON_DIR not in sys.path:
    sys.path.insert(0, _BUTTON_DIR)
from button_geometry import create_bezel, create_button_stage, mount_button, rounded_outline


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
    outer_outline = rounded_outline(outer_w, outer_h, corner_radius, corner_segments)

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

    return create_bezel(stage, prim_path, resample(outer_outline, num_pts),
                        resample(inner_outline, num_pts), depth, circular_bore=True)


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    out_path = Path(out_path)

    prim_name = params['prim_name']
    body = params['body']
    bezel = params['bezel']
    common = (spec.get('button') or {}).get('common', {})
    stage = create_button_stage(out_path, prim_name)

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

    body_segments = 32
    body_mesh = _create_circle_cylinder(stage, f'/{prim_name}/body',
                                        radius=body['radius'],
                                        height=body['height'],
                                        axis='Y', segments=body_segments)
    mount_button(body_mesh, bezel_mesh, body_segments, bezel['depth'], common)

    stage.Save()
    return out_path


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
