"""Elevator indicator geometry builder.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path

Supports variants: 'horizontal' | 'vertical' | 'square' | 'lcd_large'.
The runner pre-selects which variant's params dict to pass; variant string
is informational (used for path naming / logging).
"""

from __future__ import annotations

from pathlib import Path


def _mm_to_m(mm):
    # Convert millimeters to meters
    return mm / 1000.0


def _create_screen_plane(stage, prim_path, width, height):
    # Single quad plane on XZ, +Y normal. Includes UV for texturing.
    from pxr import UsdGeom, Gf, Sdf, Vt

    mesh = UsdGeom.Mesh.Define(stage, prim_path)

    half_w = width / 2.0
    half_h = height / 2.0

    points = [
        Gf.Vec3f(-half_w, 0, -half_h),
        Gf.Vec3f( half_w, 0, -half_h),
        Gf.Vec3f( half_w, 0,  half_h),
        Gf.Vec3f(-half_w, 0,  half_h),
    ]

    face_vertex_counts = [4]
    # Right-handed winding must agree with the authored +Y normals. The old
    # [0, 1, 2, 3] order faced -Y despite declaring +Y shading normals.
    face_vertex_indices = [0, 3, 2, 1]

    normals = [Gf.Vec3f(0, 1, 0)] * 4

    uvs = [
        Gf.Vec2f(0, 0),
        Gf.Vec2f(1, 0),
        Gf.Vec2f(1, 1),
        Gf.Vec2f(0, 1),
    ]

    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_vertex_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_vertex_indices))
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation('faceVarying')
    mesh.CreateSubdivisionSchemeAttr('none')

    primvars_api = UsdGeom.PrimvarsAPI(mesh)
    uv_primvar = primvars_api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying)
    uv_primvar.Set(Vt.Vec2fArray([uvs[i] for i in face_vertex_indices]))

    return mesh


def _place_screen(plane, center):
    """Preserve each display center; reverse its local facing, not its slot."""
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(plane)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddRotateZOp().Set(180.0)


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom, Gf, UsdPhysics

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prim_name = params['prim_name']
    # Screen tokens to render as separate display planes inside ONE frame.
    # e.g. ['number', 'direction'] -> two sub-screens; ['combined'] -> one.
    screens = params.get('screens') or ['combined']

    # mm -> m
    frame_w = _mm_to_m(params['frame_width'])
    frame_h = _mm_to_m(params['frame_height'])
    frame_d = _mm_to_m(params['frame_depth'])
    frame_t = _mm_to_m(params['frame_thickness'])
    screen_recess = _mm_to_m(params['screen_recess'])

    # Screen dimensions
    screen_w = frame_w - 2 * frame_t
    screen_h = frame_h - 2 * frame_t

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, f'/{prim_name}')
    stage.SetDefaultPrim(root.GetPrim())

    UsdGeom.Scope.Define(stage, f'/{prim_name}/looks')

    # Frame: single solid Cube
    frame = UsdGeom.Cube.Define(stage, f'/{prim_name}/frame')
    frame.CreateSizeAttr(1.0)
    frame_xf = UsdGeom.Xformable(frame)
    frame_xf.AddTranslateOp().Set(Gf.Vec3d(0, frame_d / 2.0, 0))
    frame_xf.AddScaleOp().Set(Gf.Vec3f(frame_w, frame_d, frame_h))
    UsdPhysics.CollisionAPI.Apply(frame.GetPrim())

    # Screen(s): one single-sided Plane mesh per token, recessed from the front
    # face. With multiple tokens the inner area is split along its longer axis
    # (wide frame -> columns, tall frame -> rows) with a small gap, so a single
    # physical indicator hosts several display surfaces (textured manually).
    # Each plane is named `screen_<token>` (e.g. screen_number, screen_direction).
    screen_y = frame_d - screen_recess
    n = len(screens)
    gap = _mm_to_m(params.get('screen_gap', params.get('screen_margin', 0)))
    if n == 1:
        plane = _create_screen_plane(stage, f'/{prim_name}/screen_{screens[0]}',
                                     width=screen_w, height=screen_h)
        _place_screen(plane, (0, screen_y, 0))
    elif screen_w >= screen_h:
        # wide frame -> split into N columns along X (first token leftmost)
        sub_w = (screen_w - (n - 1) * gap) / n
        for i, tok in enumerate(screens):
            cx = -screen_w / 2 + sub_w / 2 + i * (sub_w + gap)
            plane = _create_screen_plane(stage, f'/{prim_name}/screen_{tok}',
                                         width=sub_w, height=screen_h)
            _place_screen(plane, (cx, screen_y, 0))
    else:
        # tall frame -> split into N rows along Z (first token on top)
        sub_h = (screen_h - (n - 1) * gap) / n
        for i, tok in enumerate(screens):
            cz = screen_h / 2 - sub_h / 2 - i * (sub_h + gap)
            plane = _create_screen_plane(stage, f'/{prim_name}/screen_{tok}',
                                         width=screen_w, height=sub_h)
            _place_screen(plane, (0, screen_y, cz))

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/indicator')
    standalone_spec = {}
    standalone_variant = 'vertical'
    standalone_params = {
        'frame_width': 100,
        'frame_height': 200,
        'frame_depth': 15,
        'frame_thickness': 5,
        'frame_corner_radius': 3,
        'screen_margin': 3,
        'screen_recess': 1,
        'output_file': 'vertical_indicator.usda',
        'prim_name': 'vertical_indicator',
    }
    out_path = out_dir / standalone_params['output_file']
    build(standalone_spec, standalone_params, out_path, variant=standalone_variant)
    print(f"Saved geometry to {out_path}")
    app.close()
