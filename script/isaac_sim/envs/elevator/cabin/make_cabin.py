"""Elevator cabin assembly builder.

Builds cabin shell (floor / ceiling / walls / door opening) and, when invoked from
the elevator pipeline, references panel.inside + cabin_components + door at the
positions defined by the PLACEMENT tables below.

Conforms to the elevator pipeline builder contract:
    def build(spec, params, out_path, variant=None) -> Path
"""

from __future__ import annotations

import os
from pathlib import Path


# Cabin-relative coordinate frame (matches the original cabin geometry):
#   Origin: door-opening center on the exterior wall, at floor level.
#   X: left(-) / right(+). Y: -Y goes into cabin (back wall is most negative).
#   Z: 0 = floor. cabin top at Z = H (interior height).
# Each PLACEMENT entry's `pos_fn(cab)` receives the resolved cabin dims dict and
# returns (x, y, z) for the referenced asset's origin. `rot_z_deg` rotates the
# referenced asset around Z.

HANDRAIL_PLACEMENT = {
    'back':       lambda c: {'pos': (0, -(c['offset'] + c['depth']) + c['t'] + 0.02, 0.85),
                             'rot_z_deg': 0},
    'side_left':  lambda c: {'pos': (-(c['width'] / 2) + c['t'] + 0.02,
                                     -(c['offset'] + c['depth'] / 2), 0.85),
                             'rot_z_deg': -90},
    'side_right': lambda c: {'pos': ((c['width'] / 2) - c['t'] - 0.02,
                                     -(c['offset'] + c['depth'] / 2), 0.85),
                             'rot_z_deg': 90},
}

MIRROR_PLACEMENT = {
    'main': lambda c: {'pos': (0, -(c['offset'] + c['depth']) + c['t'] + 0.005, 1.4),
                       'rot_z_deg': 0},
}

INFO_BOARD_PLACEMENT = {
    'default': lambda c: {'pos': ((c['width'] / 2) - c['t'] - 0.005,
                                  -(c['offset'] + c['depth'] / 4), 1.6),
                          'rot_z_deg': -90},
}

INSIDE_RECT_LIGHT_PLACEMENT = {
    'ceiling_main': lambda c: {'pos': (0, -(c['offset'] + c['depth'] / 2), c['height'] - 0.01),
                               'rot_z_deg': 0},
}

INSIDE_CIRCLE_LIGHT_PLACEMENT = {
    'ceiling_small': lambda c: {'pos': (0, -(c['offset'] + c['depth'] / 2), c['height'] - 0.01),
                                'rot_z_deg': 0},
}

CONTROL_PANEL_PLACEMENT = {
    # Mount on the front_right wall (front-wall segment to the right of the door),
    # facing INTO the cabin (-Y). Panel asset's default front is +Y; a 180°
    # rotation around Z maps +Y → -Y so the front faces the cabin interior
    # (passengers standing toward the door). Prim Y is just inside the front wall
    # inner face (Y = -(offset + t)) so the panel back sits flush; body extends
    # inward to Y < -(offset + t). X is centered on the front_right segment,
    # whose span is X ∈ [door_opening/2, width/2] → center = door_opening/2 +
    # (width - door_opening)/4.
    'control_panel': lambda c: {'pos': (c['door_opening'] / 2
                                            + (c['width'] - c['door_opening']) / 4,
                                        -(c['offset'] + c['t']) - 0.001, 1.0),
                                'rot_z_deg': 180},
}

# Cabin-side indicator placement varies by variant:
#   - `horizontal` → above door, front-wall interior, facing -Y
#     (passengers viewing toward the door).
#   - `vertical` / `square` / `lcd_large` → above the control panel on the
#     right inner wall (same X/Y as CONTROL_PANEL_PLACEMENT), facing -X.
#     Z ~ 1.40 (panel center 1.0 + half + clearance + indicator half-height).
INDICATOR_PLACEMENT = {
    'horizontal': lambda c: {'pos': (0, -(c['offset'] + c['t']) - 0.001,
                                     c['door_height'] + 0.15),
                             'rot_z_deg': 180},
    'vertical':   lambda c: {'pos': ((c['width'] / 2) - 0.001,
                                     -(c['offset'] + 0.15),
                                     1.40),
                             'rot_z_deg': 90},
    'square':     lambda c: {'pos': ((c['width'] / 2) - 0.001,
                                     -(c['offset'] + 0.15),
                                     1.40),
                             'rot_z_deg': 90},
    'lcd_large':  lambda c: {'pos': ((c['width'] / 2) - 0.001,
                                     -(c['offset'] + 0.15),
                                     1.40),
                             'rot_z_deg': 90},
}

def _try_physx():
    """PhysxSchema 는 컨테이너(Isaac Sim)에만 존재. 호스트 usd-core 에선 None 반환."""
    try:
        from pxr import PhysxSchema
        return PhysxSchema
    except ImportError:
        return None


def _apply_articulation_root(stage, root_path):
    """cabin USD 루트에 ArticulationRootAPI 부여(+self-collision off, 컨테이너 한정).
    이 prim 이 top assembly 에서 /World/cabin 으로 참조되면 articulation 루트가 거기로 합성됨."""
    from pxr import UsdPhysics

    root_prim = stage.GetPrimAtPath(root_path)
    UsdPhysics.ArticulationRootAPI.Apply(root_prim)
    physx = _try_physx()
    if physx is not None:
        articulation_api = physx.PhysxArticulationAPI.Apply(root_prim)
        articulation_api.CreateEnabledSelfCollisionsAttr(False)
        # 극단적 질량비(cabin_frame ↔ 경량 버튼)에서 빠른 이동 중 구속 처짐 방지 → 반복 상향.
        articulation_api.CreateSolverPositionIterationCountAttr(32)
        articulation_api.CreateSolverVelocityIterationCountAttr(4)


def _make_link(stage, link_path, mass):
    """articulation 링크용 빈 Xform(RigidBodyAPI + MassAPI). 콜라이더는 자식 prim 의 CollisionAPI.
    컨테이너에선 중력 off(드라이브로 위치 유지하는 cabin/anchor 라 중력 불필요)."""
    from pxr import UsdGeom, UsdPhysics

    link = UsdGeom.Xform.Define(stage, link_path)
    link_prim = link.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(link_prim)
    UsdPhysics.MassAPI.Apply(link_prim).CreateMassAttr(mass)
    physx = _try_physx()
    if physx is not None:
        physx.PhysxRigidBodyAPI.Apply(link_prim).CreateDisableGravityAttr(True)
    return link_prim


def _fixed_joint_to_world(stage, joint_path, body_path):
    """body0 미지정 FixedJoint → body_path 를 현재 월드 포즈에 고정(샤프트 고정 베이스)."""
    from pxr import UsdPhysics

    fixed = UsdPhysics.FixedJoint.Define(stage, joint_path)
    fixed.CreateBody1Rel().SetTargets([body_path])
    return fixed


def _prismatic_z_drive(stage, joint_path, body0_path, body1_path,
                       lower_limit, upper_limit, stiffness, damping):
    """수직(Z) Prismatic + position DriveAPI(고강성). anchor/frame 가 root 원점에서 일치하므로
    localPos0=localPos1=(0,0,0) → joint 위치 0 = rest, limit 가 rest 기준."""
    from pxr import Gf, UsdPhysics

    joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    joint.CreateBody0Rel().SetTargets([body0_path])
    joint.CreateBody1Rel().SetTargets([body1_path])
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(lower_limit)
    joint.CreateUpperLimitAttr(upper_limit)
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateDampingAttr(damping)
    drive.CreateTargetPositionAttr(0.0)
    return joint


def _elevator_travel_limits(spec, default_lower=-20.0, default_upper=20.0, margin=0.5):
    """building.floors/floor_spacing/build_floor 로 cabin 수직 이동 한계(rest 기준)를 계산.
    height(floor) = floor_spacing * (idx(floor) - idx(build_floor)) 모델.
    정보가 없으면 (default_lower, default_upper) fallback."""
    building = spec.get('building') or {}
    floors = building.get('floors') or []
    floor_spacing = building.get('floor_spacing', 3.5)
    build_floor = str(building.get('build_floor', spec.get('floor', '')))
    floor_labels = [str(floor) for floor in floors]
    if not floor_labels or build_floor not in floor_labels:
        return default_lower, default_upper
    ref_idx = floor_labels.index(build_floor)
    lower = floor_spacing * (0 - ref_idx) - margin
    upper = floor_spacing * (len(floor_labels) - 1 - ref_idx) + margin
    return lower, upper


def _approximate_frame_colliders(stage, frame_path):
    """cabin_frame(동적 링크) 하위 정적 콜라이더 Mesh 에 convexHull 근사를 명시한다.

    cabin_frame 은 elevator_joint 로 움직이는 동적 강체라, 그 콜라이더 shape 가 삼각형 메시면
    PhysX 가 거부한다("triangle mesh collision cannot be a part of a dynamic body"). 벽/바닥/
    천장은 해석형 Cube 라 무관하지만, 참조된 bezel 링 등 Mesh 콜라이더는 convexHull 로 근사.

    (평탄화 전에는 여기서 중첩 RigidBody 링크의 resetXformStack/베이크/질량·중력 보정도 했으나,
     F1·F2 로 동적 RB(도어 패널·버튼 body)를 /cabin 직속 평탄 링크로 분리해 중첩이 사라졌다.
     평탄 링크의 질량·중력은 배치 시점에서 직접 설정한다.) 반환: convexHull 적용 메시 수."""
    from pxr import Usd, UsdGeom, UsdPhysics

    frame_prim = stage.GetPrimAtPath(frame_path)
    collision_meshes = [
        prim for prim in Usd.PrimRange(frame_prim)
        if prim != frame_prim and prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    for mesh_prim in collision_meshes:
        UsdPhysics.MeshCollisionAPI.Apply(mesh_prim).CreateApproximationAttr("convexHull")
    return len(collision_meshes)


def _flatten_buttons_to_frame(stage, root_prim_path, frame_path, button_slots,
                              anchor_dir, spec):
    """control_panel 에 임베드된 정적 bezel 마다, 같은 cabin-상대 pose 의 /cabin 직속 평탄 버튼
    body(`cabin_<key>_btn/body`)를 배치하고 press_joint(cabin_frame↔body)를 저작한다 (F2).

    버튼 가동부 body 가 cabin_frame 의 USD 자식이면 resetXformStack 이 필요하고 fabric 이 부모
    이동을 렌더에 반영 못 해 처진다. body 를 평탄 링크로 빼면 렌더가 정상이 된다. bezel(정적)은
    cabin_frame 하위에 남아 hole 정렬을 유지하며, body 는 bezel 과 동일 원점(local Y 동일)이라
    bezel 래퍼의 cabin-상대 변환을 그대로 body 래퍼에 복사하면 위치가 정합한다(보정 d).

    press_joint 는 body0=cabin_frame 이므로 localPos0/localRot0 를 body 의 cabin-상대 pose 로
    저작한다(보정 b; cabin_frame 이 원점이라 body 의 stage-root 변환이 곧 cabin_frame 기준).
    축은 body local +Y(누름 normal), localPos1=0·localRot1=항등(joint 프레임=body 프레임).
    반환: 평탄화한 버튼 수."""
    import re
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    bezel_pattern = re.compile(r"^cabin_(\w+)_bezel$")
    common = (spec.get('button') or {}).get('common', {})
    press_depth = common.get('press_depth', 0.002)
    press_stiffness = common.get('press_stiffness', 200.0)
    press_damping = press_stiffness * 0.2     # button_press_physics 의 기본 감쇠비
    button_mass = common.get('body_mass', 0.5)  # cabin_frame 대비 질량비 안정화

    normalized_slots = {str(key): descriptor
                        for key, descriptor in button_slots.items()}
    layer_cache = {}

    frame_prim = stage.GetPrimAtPath(frame_path)
    xform_cache = UsdGeom.XformCache()
    physx = _try_physx()

    # bezel 들을 먼저 수집(순회 중 prim 생성으로 인한 PrimRange 간섭 방지).
    bezels = [(match.group(1), prim)
              for prim in Usd.PrimRange(frame_prim)
              if (match := bezel_pattern.match(prim.GetName()))]
    actual_keys = {key for key, _prim in bezels}
    expected_keys = {key for key, descriptor in normalized_slots.items()
                     if descriptor is not None}
    if actual_keys != expected_keys:
        raise ValueError(
            f"control_panel bezel/button slot mismatch: "
            f"missing_bezels={sorted(expected_keys - actual_keys)} "
            f"unexpected_bezels={sorted(actual_keys - expected_keys)}")

    count = 0
    for key, bezel_wrapper in bezels:
        descriptor = normalized_slots.get(key)
        if not isinstance(descriptor, dict) or not descriptor.get('usd_path'):
            raise ValueError(
                f"control_panel bezel {key!r} has no resolved button asset")
        button_usd = Path(descriptor['usd_path'])
        if button_usd not in layer_cache:
            button_layer = Sdf.Layer.FindOrOpen(str(button_usd))
            if button_layer is None or not button_layer.defaultPrim:
                raise ValueError(
                    f"cabin button USD has no readable defaultPrim: {button_usd}")
            layer_cache[button_usd] = button_layer.defaultPrim
        button_root = layer_cache[button_usd]
        body_ref_path = f'/{button_root}/body'
        button_rel = os.path.relpath(str(button_usd), start=str(anchor_dir))

        # 평탄 버튼 래퍼 = bezel 래퍼와 동일 cabin-상대 pose(body 자체가 (0,body_y,0) 보정).
        bezel_world = xform_cache.GetLocalToWorldTransform(bezel_wrapper)
        btn_wrapper_path = f'{root_prim_path}/cabin_{key}_btn'
        btn_wrapper = stage.DefinePrim(btn_wrapper_path, 'Xform')
        UsdGeom.Xformable(btn_wrapper).AddTransformOp().Set(bezel_world)

        # body 서브-prim 참조(RB+collision(convexHull)+symbol subset 포함; press_joint 는
        # 미참조 → 아래서 cabin_frame 기준으로 새로 저작). 타입은 참조(Mesh)에서 합성되도록 무지정.
        body_path = f'{btn_wrapper_path}/body'
        body_prim = stage.DefinePrim(body_path)
        body_prim.GetReferences().AddReference(button_rel, body_ref_path)
        UsdPhysics.MassAPI.Apply(body_prim).CreateMassAttr(float(button_mass))
        if physx is not None:
            physx.PhysxRigidBodyAPI.Apply(body_prim).CreateDisableGravityAttr(True)

        # press_joint: body0=cabin_frame, body1=body. localPos0/Rot0 = body 의 cabin-상대 pose.
        body_world = xform_cache.GetLocalToWorldTransform(body_prim)
        translation = body_world.ExtractTranslation()
        rotation_quat = body_world.RemoveScaleShear().ExtractRotationQuat()
        joint = UsdPhysics.PrismaticJoint.Define(stage, f'{btn_wrapper_path}/press_joint')
        joint.CreateBody0Rel().SetTargets([frame_path])
        joint.CreateBody1Rel().SetTargets([body_path])
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(translation))
        joint.CreateLocalRot0Attr(Gf.Quatf(rotation_quat))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
        joint.CreateLowerLimitAttr(-float(press_depth))
        joint.CreateUpperLimitAttr(0.0)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateStiffnessAttr(float(press_stiffness))
        drive.CreateDampingAttr(float(press_damping))
        count += 1
    return count


def _flatten_door_to_frame(stage, door_instance_path, frame_path):
    """평탄 참조된 도어의 각 패널 joint body0 를 cabin_frame 으로 retarget + 프레임 재계산 (F1).

    도어를 cabin_frame 하위가 아니라 /cabin 직속(평탄)으로 참조하면, 패널 RigidBody 가 다른
    RigidBody(cabin_frame)의 USD 자식이 아니게 되어 resetXformStack 없이도 렌더가 정상
    (부모 이동을 fabric 이 추종)이 된다. 단 자산 조인트의 body0=door_anchor 는 평탄 상태에서
    RigidBody 조상이 없어 world 로 해석되므로, 여기서 body0 를 cabin_frame 으로 바꾸고
    joint 프레임(localPos0/localRot0)을 cabin_frame 기준으로 다시 쓴다.

    cabin_frame 과 cabin 루트가 모두 원점(0,0,0)에 있어, panel 의 stage-root 기준 local-to-world
    변환이 곧 cabin_frame 기준 변환이다(좌표 단순화). localPos1/localRot1(=0/항등, body1=panel
    원점)과 axis 는 자산 저작값을 그대로 둔다. 반환: retarget 한 joint 수."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    door_prim = stage.GetPrimAtPath(door_instance_path)
    xform_cache = UsdGeom.XformCache()
    retargeted = 0
    for prim in Usd.PrimRange(door_prim):
        if not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        joint = UsdPhysics.PrismaticJoint(prim)
        body1_targets = joint.GetBody1Rel().GetTargets()
        if not body1_targets:
            continue
        panel_prim = stage.GetPrimAtPath(body1_targets[0])
        if not panel_prim.IsValid():
            continue
        # panel 원점(localPos1=0 위치)의 cabin_frame 기준 pose 를 joint body0 프레임으로.
        panel_world = xform_cache.GetLocalToWorldTransform(panel_prim)
        translation = panel_world.ExtractTranslation()
        rotation_quat = panel_world.RemoveScaleShear().ExtractRotationQuat()
        joint.GetBody0Rel().SetTargets([frame_path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(translation))
        joint.CreateLocalRot0Attr(Gf.Quatf(rotation_quat))
        retargeted += 1
    return retargeted


def _create_material(stage, root_path, name, mat_config):
    from pxr import UsdShade, Sdf, Gf

    mat_path = f'{root_path}/looks/{name}'
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f'{mat_path}/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mat_config['diffuse']))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(mat_config['roughness'])
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(mat_config['metallic'])
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def _make_part(stage, path, translate, scale, material):
    from pxr import UsdGeom, UsdShade, UsdPhysics, Gf

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube_xform = UsdGeom.Xformable(cube)
    cube_xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    cube_xform.AddScaleOp().Set(Gf.Vec3d(*scale))
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(material)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _add_reference(stage, prim_path, ref_usd_abs, anchor_dir, placement):
    """Add a USD reference using a path RELATIVE TO `anchor_dir` (the layer's directory).

    This is the core of the self-contained guarantee: every cross-USD ref is
    written as a layer-relative path so the whole <ev_name>/ directory can be
    moved without breaking references.
    """
    from pxr import UsdGeom, Gf

    ref_rel = os.path.relpath(str(ref_usd_abs), start=str(anchor_dir))
    prim = stage.DefinePrim(prim_path, 'Xform')
    prim.GetReferences().AddReference(ref_rel)

    ref_xform = UsdGeom.Xformable(prim)
    ref_xform.AddTranslateOp().Set(Gf.Vec3d(*placement['pos']))
    if placement.get('rot_z_deg'):
        ref_xform.AddRotateZOp().Set(float(placement['rot_z_deg']))


def build(spec: dict, params: dict, out_path: Path, variant: str | None = None) -> Path:
    from pxr import Usd, UsdGeom

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ─── Resolve cabin dims ───
    prim_name = params['prim_name']
    width = params['width']
    depth = params['depth']
    height = params['height']
    offset = params['door_offset']
    door_w = params['door_opening']
    door_h = params['door_height']

    t = params['wall_thickness']

    mat_cfg = (spec.get('cabin') or {}).get('materials', {
        'floor':   {'diffuse': [0.25, 0.25, 0.25], 'roughness': 0.7, 'metallic': 0.0},
        'wall':    {'diffuse': [0.7, 0.7, 0.7],    'roughness': 0.3, 'metallic': 0.8},
        'ceiling': {'diffuse': [0.9, 0.9, 0.9],    'roughness': 0.5, 'metallic': 0.0},
    })

    # Derived dims
    total_d = offset + depth
    side_w = (width - door_w) / 2.0
    top_h = height - door_h

    # ─── Stage ───
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root_prim_path = f'/{prim_name}'
    root = UsdGeom.Xform.Define(stage, root_prim_path)
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, f'{root_prim_path}/looks')

    floor_mat = _create_material(stage, root_prim_path, 'floor_material',   mat_cfg['floor'])
    wall_mat  = _create_material(stage, root_prim_path, 'wall_material',    mat_cfg['wall'])
    ceil_mat  = _create_material(stage, root_prim_path, 'ceiling_material', mat_cfg['ceiling'])

    # ─── Articulation 골격 (A1) ───
    # cabin 전체를 1개 PhysX articulation 으로 모델링한다(KINEMATIC_CABIN_PLAN §2).
    #   root(ArticulationRoot) ─ shaft_anchor(fixed base) ─[elevator_joint:Z]─ cabin_frame
    # 벽/바닥/천장 + 참조 컴포넌트는 cabin_frame 의 자식(콜라이더 shape)이 되어 함께 이동.
    # anchor·frame 둘 다 root 원점(0,0,0)에 두어 joint 앵커가 일치 → 좌표 보존 + limit 가 rest 기준.
    art_cfg = (spec.get('cabin') or {}).get('articulation', {})
    frame_path  = f'{root_prim_path}/cabin_frame'
    anchor_path = f'{root_prim_path}/shaft_anchor'

    _apply_articulation_root(stage, root_prim_path)
    _make_link(stage, anchor_path, mass=art_cfg.get('anchor_mass', 1.0))
    _fixed_joint_to_world(stage, f'{root_prim_path}/anchor_fixed', anchor_path)
    _make_link(stage, frame_path, mass=art_cfg.get('frame_mass', 200.0))

    lower_limit, upper_limit = _elevator_travel_limits(spec)
    _prismatic_z_drive(stage, f'{root_prim_path}/elevator_joint', anchor_path, frame_path,
                       lower_limit=lower_limit, upper_limit=upper_limit,
                       stiffness=art_cfg.get('elevator_stiffness', 1.0e6),
                       damping=art_cfg.get('elevator_damping', 1.0e5))

    # ─── Floor / Ceiling / Walls (cabin_frame 의 콜라이더 shape) ───
    _make_part(stage, f'{frame_path}/floor',
               translate=(0, -(offset + depth / 2), -t / 2),
               scale=(width + 2 * t, depth, t),
               material=floor_mat)

    _make_part(stage, f'{frame_path}/ceiling',
               translate=(0, -total_d / 2, height + t / 2),
               scale=(width + 2 * t, total_d, t),
               material=ceil_mat)

    _make_part(stage, f'{frame_path}/back_wall',
               translate=(0, -(offset + depth + t / 2), height / 2),
               scale=(width + 2 * t, t, height),
               material=wall_mat)

    _make_part(stage, f'{frame_path}/left_wall',
               translate=(-(width / 2 + t / 2), -(offset + depth / 2), height / 2),
               scale=(t, depth, height),
               material=wall_mat)

    _make_part(stage, f'{frame_path}/right_wall',
               translate=(width / 2 + t / 2, -(offset + depth / 2), height / 2),
               scale=(t, depth, height),
               material=wall_mat)

    if side_w > 0.001:
        _make_part(stage, f'{frame_path}/front_left',
                   translate=(-(door_w / 2 + side_w / 2), -(offset + t / 2), height / 2),
                   scale=(side_w, t, height),
                   material=wall_mat)
        _make_part(stage, f'{frame_path}/front_right',
                   translate=(door_w / 2 + side_w / 2, -(offset + t / 2), height / 2),
                   scale=(side_w, t, height),
                   material=wall_mat)

    if top_h > 0.001:
        _make_part(stage, f'{frame_path}/front_top',
                   translate=(0, -(offset + t / 2), door_h + top_h / 2),
                   scale=(door_w, t, top_h),
                   material=wall_mat)

    # ─── Component References (runner mode only) ───
    # `params['components']` is populated by build_elevator.py (tuple shape
    # documented at the loop below). When called standalone, this is empty and
    # only the cabin shell is built.
    cab_dims = {'width': width, 'depth': depth, 'height': height,
                'offset': offset, 't': t,
                'door_opening': door_w, 'door_height': door_h}

    placement_tables = {
        'handrail':            HANDRAIL_PLACEMENT,
        'mirror':              MIRROR_PLACEMENT,
        'info_board':          INFO_BOARD_PLACEMENT,
        'inside_rect_light':   INSIDE_RECT_LIGHT_PLACEMENT,
        'inside_circle_light': INSIDE_CIRCLE_LIGHT_PLACEMENT,
        'control_panel':       CONTROL_PANEL_PLACEMENT,
        'indicator':           INDICATOR_PLACEMENT,
    }

    anchor_dir = out_path.parent
    # Components: (placement_group, instance_prim_name, placement_key, usd_path)
    # with an OPTIONAL 5th element: a dict of per-instance overrides. Currently
    # {'z_offset': float} stacks multiple cabin indicators along Z. Plain 4-tuples
    # (cabin_components / control_panel) stay valid via the *rest capture.
    door_instance_paths = []   # 평탄 참조한 도어 인스턴스(joint retarget 대상, F1)
    for comp in params.get('components', []):
        comp_type, instance_name, placement_key, comp_usd_abs, *rest = comp
        extra = rest[0] if rest else {}
        if 'pos' in extra:
            # 명시적 배치 (cabin door 등) — PLACEMENT 테이블 대신 직접 좌표 사용.
            placement = {'pos': tuple(extra['pos']),
                         'rot_z_deg': extra.get('rot_z_deg', 0)}
        else:
            table = placement_tables.get(comp_type)
            if table is None:
                # Unknown component type — skip silently rather than fail the assembly.
                continue
            pos_fn = table.get(placement_key)
            if pos_fn is None:
                continue
            placement = dict(pos_fn(cab_dims))
            z_off = extra.get('z_offset', 0.0)
            if z_off:
                x, y, z = placement['pos']
                placement['pos'] = (x, y, z + z_off)
        # 도어는 /cabin 직속 평탄 링크로 참조(렌더 정상, F1) → 이후 joint body0 를 cabin_frame
        # 으로 retarget. 그 외 컴포넌트는 cabin_frame 하위(정적/중첩, cabin 과 함께 이동).
        if comp_type == 'door':
            child = f'{root_prim_path}/{instance_name}'
            door_instance_paths.append(child)
        else:
            child = f'{frame_path}/{instance_name}'
        _add_reference(stage, child, comp_usd_abs, anchor_dir, placement)

    # 평탄 참조한 도어: 각 패널 door_joint 의 body0 를 cabin_frame 으로 retarget (F1).
    for door_instance_path in door_instance_paths:
        _flatten_door_to_frame(stage, door_instance_path, frame_path)

    # control_panel 임베드 bezel 마다 /cabin 직속 평탄 버튼 body + press_joint 저작 (F2).
    button_slots = params.get('button_slots') or {}
    if button_slots:
        _flatten_buttons_to_frame(stage, root_prim_path, frame_path,
                                  button_slots, anchor_dir, spec)

    # 참조 해소 후: cabin_frame(동적 링크) 하위 정적 콜라이더 Mesh(bezel 등)에 convexHull.
    # (동적 RB 는 F1·F2 로 평탄 분리됨 — 중첩 RB resetXformStack 보정은 더 이상 불필요.)
    _approximate_frame_colliders(stage, frame_path)

    stage.Save()
    return out_path


if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})

    out_dir = Path('/workspace/frontier_simulation/source/isaac_sim/assets/elevator/cabin')
    standalone_spec = {
        'cabin': {
            'materials': {
                'floor':   {'diffuse': [0.25, 0.25, 0.25], 'roughness': 0.7, 'metallic': 0.0},
                'wall':    {'diffuse': [0.7, 0.7, 0.7],    'roughness': 0.3, 'metallic': 0.8},
                'ceiling': {'diffuse': [0.9, 0.9, 0.9],    'roughness': 0.5, 'metallic': 0.0},
            },
        }
    }
    # Build all 3 cabin variants (matches pre-refactor `--type all` behavior).
    variants = {
        'center':    {'filename': 'center_opening_cabin.usda',
                      'prim_name': 'center_opening_cabin',
                      'width': 2.1, 'depth': 1.4, 'height': 2.5,
                      'wall_thickness': 0.01, 'door_opening': 1.0,
                      'door_height': 2.1, 'door_offset': 0.06},
        'side':      {'filename': 'side_opening_cabin.usda',
                      'prim_name': 'side_opening_cabin',
                      'width': 1.8, 'depth': 1.4, 'height': 2.5,
                      'wall_thickness': 0.01, 'door_opening': 0.9,
                      'door_height': 2.1, 'door_offset': 0.06},
        'two_speed': {'filename': 'two_speed_cabin.usda',
                      'prim_name': 'two_speed_cabin',
                      'width': 2.4, 'depth': 2.0, 'height': 2.5,
                      'wall_thickness': 0.01, 'door_opening': 1.8,
                      'door_height': 2.1, 'door_offset': 0.09},
    }
    for name, params in variants.items():
        out_path = out_dir / params['filename']
        build(standalone_spec, params, out_path, variant=name)
        print(f"Saved cabin '{name}' to {out_path}")
    app.close()
