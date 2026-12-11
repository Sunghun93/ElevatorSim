"""Button press physics — shared helper for all button geometry builders.

버튼 `body` prim 을 정적 `bezel` 앵커에 **PrismaticJoint + 복원 스프링**으로 물리화한다.
로봇 손가락이 body 를 밀면 sim 이 변위로 누름을 감지할 수 있게 된다(감지는 ButtonController 책임).

설계 근거: COLLECTOR_DESIGN.md §3 (부족분 A — A1 물리 누름).
- press 축 = 버튼 정면 normal = **local +Y** (모든 버튼 공통, 실측 §9.1). 누름 방향 = −Y.
- 이동 범위 = `[-press_depth, 0]` (0 = 평상시, −press_depth = 최대 눌림 스토퍼).
- 복원 스프링 = DriveAPI(linear), target=0, stiffness=`press_stiffness`.

이 헬퍼는 **USD 저작만** 수행한다(usd-core 로 검증 가능). 질량·감쇠 등 PhysX 런타임 안정성
튜닝은 컨테이너 단계 몫이며, 기본값은 보수적으로 둔다.

빌더 계약: 각 `make_*_button.py` 의 build() 가 body/bezel mesh 생성 후 본 함수를 1회 호출.
"""

from __future__ import annotations


# body 가 너무 무거우면 스프링이 못 밀어 올리고, 너무 가벼우면 진동한다.
# 손가락이 미는 작은 버튼 부품이므로 보수적 소질량 기본값(컨테이너에서 재튜닝 가능).
DEFAULT_BODY_MASS = 0.02  # kg
# 임계감쇠 근사를 위한 damping 비율(= 2*sqrt(stiffness*mass) 의 대략값 대신 단순 비례).
# 과도 진동 억제용 보수값. 컨테이너에서 재튜닝.
DEFAULT_DAMPING_RATIO = 0.2


def reverse_button_facing(body_prim, bezel_prim):
    """Turn centered leaf meshes 180° without moving their mounting centers.

    Author on the meshes, not the leaf root: the cabin builder references
    /body and /bezel independently and would lose a root-only rotation.
    Call before apply_press_physics so joint frames use the final rest pose.
    """
    from pxr import UsdGeom

    for prim in (body_prim, bezel_prim):
        UsdGeom.Xformable(prim).AddRotateZOp().Set(180.0)


def apply_press_physics(
    body_prim,
    anchor_prim,
    press_depth: float,
    press_stiffness: float,
    *,
    axis: str = "Y",
    joint_name: str = "press_joint",
    body_mass: float = DEFAULT_BODY_MASS,
    damping: float | None = None,
):
    """`body_prim` 을 `anchor_prim` 에 prismatic 슬라이드 + 복원 스프링으로 결합한다.

    Args:
        body_prim:      눌리는 본체 mesh prim (이동체, RigidBody 가 된다).
        anchor_prim:    정적 앵커 prim (보통 bezel — RigidBody 아님 → world 고정).
        press_depth:    최대 눌림 이동량(m, 양수). 이동 한계 = [-press_depth, 0].
        press_stiffness:복원 스프링 강성(N/m). 변위×강성 = 누른 힘(VLA 입력 후보).
        axis:           슬라이드 축(버튼 local frame). 기본 "Y"(정면 normal).
        joint_name:     생성할 joint prim 이름(버튼 root 하위).
        body_mass:      body 질량(kg). 응답성/안정성용 소질량.
        damping:        스프링 감쇠. None 이면 stiffness 비례 기본값.

    Returns:
        생성한 PrismaticJoint prim.
    """
    from pxr import Gf, UsdGeom, UsdPhysics

    if press_depth <= 0.0:
        raise ValueError(f"press_depth must be positive, got {press_depth}")
    if press_stiffness <= 0.0:
        raise ValueError(f"press_stiffness must be positive, got {press_stiffness}")

    stage = body_prim.GetStage()
    body_path = body_prim.GetPath()
    anchor_path = anchor_prim.GetPath()
    button_root_path = body_path.GetParentPath()
    joint_path = button_root_path.AppendChild(joint_name)

    # --- body 를 동적 강체로 만든다(앵커는 강체 아님 → 정적 world 앵커 역할) ---
    UsdPhysics.RigidBodyAPI.Apply(body_prim)
    mass_api = UsdPhysics.MassAPI.Apply(body_prim)
    mass_api.CreateMassAttr(float(body_mass))
    # body 는 빌더에서 이미 CollisionAPI 적용됨 — 누락 시 손가락 접촉이 안 되므로 보강.
    if not body_prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(body_prim)
    # 삼각형 메시는 dynamic body 콜라이더가 될 수 없다(PhysX). 명시 안 하면 런타임에
    # "triangle mesh ... cannot be a part of a dynamic body" 에러 후 convexHull 로 자동 폴백.
    # 버튼 body 는 원기둥/둥근사각(원래 convex)이라 convexHull 이 정확하고 저렴 → 명시.
    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(body_prim)
    mesh_collision.CreateApproximationAttr("convexHull")

    # Rest frame = body frame, expressed in anchor coordinates. Translation
    # subtraction alone is wrong once either mesh is rotated.
    cache = UsdGeom.XformCache()
    body_in_anchor = (cache.GetLocalToWorldTransform(body_prim)
                      * cache.GetLocalToWorldTransform(anchor_prim).GetInverse())
    offset_in_anchor = body_in_anchor.ExtractTranslation()
    rotation_in_anchor = body_in_anchor.RemoveScaleShear().ExtractRotationQuat()

    # --- PrismaticJoint: anchor(body0) ─ body(body1), rest = 현재 상대 포즈 ---
    joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    joint.CreateBody0Rel().SetTargets([anchor_path])
    joint.CreateBody1Rel().SetTargets([body_path])
    joint.CreateAxisAttr(axis)
    # joint 프레임을 body 원점에 두고(localPos1=0), anchor 쪽엔 상대 오프셋을 둔다.
    joint.CreateLocalPos0Attr(Gf.Vec3f(offset_in_anchor))
    joint.CreateLocalRot0Attr(Gf.Quatf(rotation_in_anchor))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
    # 눌림 = −axis 방향. 평상시 0, 최대 −press_depth 에서 스토퍼.
    joint.CreateLowerLimitAttr(-float(press_depth))
    joint.CreateUpperLimitAttr(0.0)

    # --- 복원 스프링: target=0 으로 항상 평상시 위치로 되돌린다 ---
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateStiffnessAttr(float(press_stiffness))
    if damping is None:
        damping = float(press_stiffness) * DEFAULT_DAMPING_RATIO
    drive.CreateDampingAttr(float(damping))

    return joint.GetPrim()
