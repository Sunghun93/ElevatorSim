"""Direction-independent spawn anchor from the authored hall panel."""
def panel_spawn_geometry(stage, buttons, floor):
    from pxr import Usd, UsdGeom, Gf
    # Always resolve the same panel for both demonstration directions.
    roots = []
    for role in ('hall_up', 'hall_down'):
        path = buttons.body_path_for(role, floor)
        if path is None:
            raise ValueError(f'Balanced collection requires {role}:{floor}')
        prim = stage.GetPrimAtPath(path)
        while prim.IsValid() and prim.GetName() != 'panel':
            prim = prim.GetParent()
        if not prim.IsValid():
            raise ValueError(f'No panel ancestor for {path}')
        roots.append(prim)
    if roots[0].GetPath() != roots[1].GetPath():
        raise ValueError('Up/down must belong to the same hall panel')
    panel = roots[0]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
    center = cache.ComputeWorldBound(panel).ComputeAlignedRange().GetMidpoint()
    xform = UsdGeom.Xformable(panel).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    normal = xform.TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()
    return center, normal
