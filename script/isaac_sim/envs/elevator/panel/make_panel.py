"""Elevator exterior call panel geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path

Rectangle panels retain legacy square cutouts; circle panels have round bores.
"""

from __future__ import annotations

from pathlib import Path
import sys

_PANEL_DIR = str(Path(__file__).resolve().parent)
if _PANEL_DIR not in sys.path:
    sys.path.insert(0, _PANEL_DIR)
from call_panel_geometry import resolve_call_panel_layout, circle_panel_surface, extrude_surface


def _build_circle(params, layout, out_path):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf

    root = '/' + params['prim_name']
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.Scope.Define(stage, root + '/looks')
    radius, depth = layout['width'] / 2, layout['depth']
    vertices, triangles = circle_panel_surface(radius, layout['hole_w'] / 2, layout['centers'])
    points, faces = extrude_surface(vertices, triangles, depth)
    mesh = UsdGeom.Mesh.Define(stage, root + '/disk')
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateExtentAttr([(-radius, 0, -radius), (radius, depth, radius)])
    normals, uvs = [], []
    for face in faces:
        a, b, c = [Gf.Vec3d(*points[i]) for i in face[:3]]
        normal = Gf.Cross(b - a, c - a).GetNormalized()
        normals.extend([Gf.Vec3f(normal)] * len(face))
        if len(face) == 3:
            uvs.extend([(points[i][0] / (2 * radius) + 0.5,
                         points[i][2] / (2 * radius) + 0.5) for i in face])
        else:
            length = (Gf.Vec3d(*points[face[-1]]) - a).GetLength()
            uvs.extend([(0, 0), (0, 1), (length / depth, 1), (length / depth, 0)])
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation('faceVarying')
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                         UsdGeom.Tokens.faceVarying).Set(uvs)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    # Static triangle mesh: convexHull would close both button openings.
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
    plate = UsdGeom.Cylinder.Define(stage, root + '/back_plate')
    plate.CreateAxisAttr('Y')
    plate.CreateRadiusAttr(radius)
    plate.CreateHeightAttr(0.002)
    plate.CreateExtentAttr([(-radius, -0.001, -radius), (radius, 0.001, radius)])
    UsdGeom.Xformable(plate).AddTranslateOp().Set(Gf.Vec3d(0, 0.001, 0))
    UsdPhysics.CollisionAPI.Apply(plate.GetPrim())
    stage.Save()
    return out_path


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    layout = resolve_call_panel_layout(params)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if layout['shape'] == 'circle':
        return _build_circle(params, layout, out_path)

    from pxr import Usd, UsdGeom, Gf, UsdPhysics

    prim_name = params['prim_name']

    # Panel dimensions
    panel_w = params['width']
    panel_h = params['height']
    panel_depth = params['depth']

    # Hole spec. When a hall button is selected, its normalized bezel bore
    # determines the actual cutout; the configured size remains the empty-hole
    # fallback for button-skip/legacy calls.
    hole_cfg = params['hole']
    button_mount = params.get('button_mount')
    hole_w = float(button_mount['inner_w'] if button_mount else hole_cfg['width'])
    hole_h = float(button_mount['inner_h'] if button_mount else hole_cfg['height'])
    hole_margin_top = hole_cfg['margin_top']
    hole_spacing = hole_cfg['spacing']
    if hole_w <= 0.0 or hole_h <= 0.0:
        raise ValueError(
            f"call_panel: hole dimensions must be positive, got "
            f"({hole_w}, {hole_h})")
    if hole_w >= panel_w:
        raise ValueError(
            f"call_panel: button cutout width {hole_w:.4f} m does not fit "
            f"panel width {panel_w:.4f} m")
    if hole_h >= hole_spacing:
        raise ValueError(
            f"call_panel: button cutout height {hole_h:.4f} m overlaps the "
            f"next hole at spacing {hole_spacing:.4f} m")
    if button_mount:
        if not (button_mount['body_w'] < hole_w < button_mount['outer_w']
                and button_mount['body_h'] < hole_h < button_mount['outer_h']):
            raise ValueError(
                f"call_panel: expected button body < cutout < bezel outer, "
                f"got mount={button_mount}")
        if button_mount['outer_w'] > panel_w:
            raise ValueError(
                f"call_panel: bezel width {button_mount['outer_w']:.4f} m "
                f"exceeds panel width {panel_w:.4f} m")

    # Hole center Z coordinates (relative to panel center)
    half_h = panel_h / 2.0
    hole_1_z = half_h - hole_margin_top
    hole_2_z = half_h - hole_margin_top - hole_spacing
    outer_h = float(button_mount['outer_h']) if button_mount else hole_h
    for hole_name, hole_z in (('upper', hole_1_z), ('lower', hole_2_z)):
        if abs(hole_z) + outer_h / 2.0 > half_h:
            raise ValueError(
                f"call_panel: {hole_name} button bezel exceeds panel height; "
                f"center_z={hole_z:.4f} outer_h={outer_h:.4f} "
                f"panel_h={panel_h:.4f}")
    if outer_h > hole_spacing:
        raise ValueError(
            f"call_panel: adjacent button bezels overlap/touch; "
            f"outer_h={outer_h:.4f} spacing={hole_spacing:.4f}")

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    panel = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(panel.GetPrim())

    UsdGeom.Scope.Define(stage, f'/{prim_name}/looks')

    def make_box(prim_path, w, h, d, pos):
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.GetSizeAttr().Set(1.0)
        cube_xform = UsdGeom.Xformable(cube)
        cube_xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
        cube_xform.AddScaleOp().Set(Gf.Vec3f(w, d, h))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube

    half_w = panel_w / 2.0
    half_hole_h = hole_h / 2.0

    # Hole Z ranges
    h1_top = hole_1_z + half_hole_h
    h1_bot = hole_1_z - half_hole_h
    h2_top = hole_2_z + half_hole_h
    h2_bot = hole_2_z - half_hole_h

    # Left/right pillar width
    pillar_w = (panel_w - hole_w) / 2.0

    # Y center (origin = back face, panel extends in +Y)
    panel_y = panel_depth / 2.0

    # Top section
    top_h = half_h - h1_top
    if top_h > 0:
        make_box(f'/{prim_name}/top_section',
                 w=panel_w, h=top_h, d=panel_depth,
                 pos=(0, panel_y, h1_top + top_h / 2))

    # Hole 1 left/right pillars
    make_box(f'/{prim_name}/hole_1_left',
             w=pillar_w, h=hole_h, d=panel_depth,
             pos=(-(half_w - pillar_w / 2), panel_y, hole_1_z))

    make_box(f'/{prim_name}/hole_1_right',
             w=pillar_w, h=hole_h, d=panel_depth,
             pos=(half_w - pillar_w / 2, panel_y, hole_1_z))

    # Mid section
    mid_h = h1_bot - h2_top
    if mid_h > 0:
        make_box(f'/{prim_name}/mid_section',
                 w=panel_w, h=mid_h, d=panel_depth,
                 pos=(0, panel_y, h2_top + mid_h / 2))

    # Hole 2 left/right pillars
    make_box(f'/{prim_name}/hole_2_left',
             w=pillar_w, h=hole_h, d=panel_depth,
             pos=(-(half_w - pillar_w / 2), panel_y, hole_2_z))

    make_box(f'/{prim_name}/hole_2_right',
             w=pillar_w, h=hole_h, d=panel_depth,
             pos=(half_w - pillar_w / 2, panel_y, hole_2_z))

    # Bottom section
    bot_h = h2_bot - (-half_h)
    if bot_h > 0:
        make_box(f'/{prim_name}/bottom_section',
                 w=panel_w, h=bot_h, d=panel_depth,
                 pos=(0, panel_y, -half_h + bot_h / 2))

    # Back plate (button stopper, flush against wall)
    make_box(f'/{prim_name}/back_plate',
             w=panel_w, h=panel_h, d=0.002,
             pos=(0, 0.001, 0))

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/panel')
    standalone_spec = {}
    standalone_params = {
        'filename': 'call_panel.usda',
        'prim_name': 'call_panel',
        'width': 0.12,
        'height': 0.25,
        'depth': 0.025,
        'hole': {
            'width': 0.05,
            'height': 0.05,
            'margin_top': 0.045,
            'spacing': 0.08,
        },
    }
    out_path = out_dir / standalone_params['filename']
    build(standalone_spec, standalone_params, out_path)
    print(f"Saved panel to {out_path}")
    app.close()
