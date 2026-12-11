"""Door drive physics — shared helper for door panel builders (A3).

각 도어 패널 prim 을 articulation **링크**로 만들고, 정적 앵커(참조 시 cabin_frame 으로
해석)에 **PrismaticJoint(X) + position drive** 로 결합한다. 닫힘=joint 0, 열림=open_x.
개폐 명령(target 위치)은 런타임 DoorController(A5) 가 준다.

설계 근거: KINEMATIC_CABIN_PLAN §2/§3 (도어 = position drive 링크). button_press_physics 의
도어판. 버튼과 달리 스프링 복귀가 아니라 컨트롤러가 0(닫힘)/open_x(열림) 목표를 지정한다.

- 앵커(body0): door USD 내부의 정적 prim(RigidBody 아님). cabin 에 참조되면 PhysX 가
  최근접 RigidBody 조상 = cabin_frame 으로 해석 → 도어가 cabin 과 함께 이동(버튼 bezel 과 동일).
- 축 = local X(개폐 방향, 빌더 실측). limit = [min(0,open_x), max(0,open_x)] → 부호 무관.
- position drive: 고강성(추종오차 최소). 중력은 off(가동부는 drive 로 위치 유지).

USD 저작만 수행(usd-core 검증 가능). 질량/강성 런타임 튜닝은 컨테이너 몫(보수적 기본값).
"""

from __future__ import annotations


DEFAULT_PANEL_MASS = 20.0        # kg (도어 패널 1장)
DEFAULT_STIFFNESS = 2.0e4        # N/m (A0 도어 검증값)
DEFAULT_DAMPING = 2.0e3          # N·s/m


def _try_physx():
    try:
        from pxr import PhysxSchema
        return PhysxSchema
    except ImportError:
        return None


def _local_translate(prim):
    """prim 의 local translate op 값을 Gf.Vec3d 로 반환(없으면 0 벡터)."""
    from pxr import Gf, UsdGeom

    xformable = UsdGeom.Xformable(prim)
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            value = op.Get()
            if value is not None:
                return Gf.Vec3d(value)
    return Gf.Vec3d(0.0, 0.0, 0.0)


def create_cabin_door_stage(out_path, prim_name):
    from pxr import Usd, UsdGeom

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, f'/{prim_name}').GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.Scope.Define(stage, root.GetPath().AppendChild('looks'))
    # Inside a cabin reference this anchor resolves to the cabin_frame rigid body.
    UsdGeom.Xform.Define(stage, root.GetPath().AppendChild('door_anchor'))
    return stage


def create_driven_panel(stage, name, params, *, width, x, y, open_x):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    root = stage.GetDefaultPrim()
    panel = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(name))
    panel.GetSizeAttr().Set(1.0)
    height = params['height']
    panel.AddTranslateOp().Set(Gf.Vec3d(x, y, height / 2))
    panel.AddScaleOp().Set(Gf.Vec3f(width, params['thickness'], height))

    prim = panel.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.CreateAttribute('cabin:openX', Sdf.ValueTypeNames.Float).Set(float(open_x))
    tuning = {key: float(params[key]) for key in ('stiffness', 'damping')
              if params.get(key) is not None}
    apply_door_drive(prim, root.GetChild('door_anchor'), open_x=open_x, **tuning)
    return prim


def apply_door_drive(
    panel_prim,
    anchor_prim,
    open_x: float,
    *,
    axis: str = "X",
    joint_name: str | None = None,
    panel_mass: float = DEFAULT_PANEL_MASS,
    stiffness: float = DEFAULT_STIFFNESS,
    damping: float = DEFAULT_DAMPING,
    disable_gravity: bool = True,
):
    """`panel_prim` 을 링크화하고 `anchor_prim` 에 PrismaticJoint(축 X) + position drive 로 결합.

    Args:
        panel_prim:  도어 패널 prim(이동 링크, RigidBody 가 된다). 이미 CollisionAPI 적용 가정.
        anchor_prim: 정적 앵커 prim(RigidBody 아님 → 참조 시 cabin_frame 으로 해석).
        open_x:      열림 변위(m, +/-). 닫힘=0, 열림=open_x. limit = [min(0,open_x), max(0,open_x)].
        axis:        개폐 축(패널 local). 기본 "X".
        joint_name:  생성할 joint prim 이름(door root 하위). None 이면 '<panel>_joint'.
        panel_mass:  패널 질량(kg).
        stiffness:   position drive 강성(N/m). 닫힘/열림 추종.
        damping:     drive 감쇠(N·s/m).
        disable_gravity: 컨테이너에서 패널 중력 off(drive 로 위치 유지). 호스트는 무시.

    Returns:
        생성한 PrismaticJoint prim.
    """
    from pxr import Gf, UsdPhysics

    stage = panel_prim.GetStage()
    panel_path = panel_prim.GetPath()
    anchor_path = anchor_prim.GetPath()
    door_root_path = panel_path.GetParentPath()
    if joint_name is None:
        joint_name = f"{panel_path.name}_joint"
    joint_path = door_root_path.AppendChild(joint_name)

    # --- 패널을 동적 강체(링크)로 ---
    UsdPhysics.RigidBodyAPI.Apply(panel_prim)
    UsdPhysics.MassAPI.Apply(panel_prim).CreateMassAttr(float(panel_mass))
    if not panel_prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(panel_prim)
    physx = _try_physx()
    if physx is not None and disable_gravity:
        physx.PhysxRigidBodyAPI.Apply(panel_prim).CreateDisableGravityAttr(True)

    # --- rest(닫힘) 상태 anchor↔panel 상대 오프셋 ---
    panel_translate = _local_translate(panel_prim)
    anchor_translate = _local_translate(anchor_prim)
    offset_in_anchor = panel_translate - anchor_translate

    # --- PrismaticJoint: anchor(body0) ─ panel(body1) ---
    joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    joint.CreateBody0Rel().SetTargets([anchor_path])
    joint.CreateBody1Rel().SetTargets([panel_path])
    joint.CreateAxisAttr(axis)
    joint.CreateLocalPos0Attr(Gf.Vec3f(offset_in_anchor))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
    lower_limit = min(0.0, float(open_x))
    upper_limit = max(0.0, float(open_x))
    joint.CreateLowerLimitAttr(lower_limit)
    joint.CreateUpperLimitAttr(upper_limit)

    # --- position drive: 닫힘(0)이 기본 목표. DoorController(A5) 가 open_x 로 변경 ---
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateStiffnessAttr(float(stiffness))
    drive.CreateDampingAttr(float(damping))

    return joint.GetPrim()
