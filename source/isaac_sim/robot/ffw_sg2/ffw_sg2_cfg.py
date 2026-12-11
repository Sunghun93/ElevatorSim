"""FFW_SG2 (ROBOTIS AI-Worker) 로봇 Isaac Lab Asset Configuration — collector 용.

로봇 구조:
    - 양팔 7-DOF 매니퓰레이터: arm_l_joint1~7 / arm_r_joint1~7
    - 그리퍼: gripper_l_joint1~4 / gripper_r_joint1~4 (master+slave)
    - 틸트-팬 헤드: head_joint1(tilt/pitch) / head_joint2(pan/yaw)
    - 수직 lift: lift_joint (cyclo movel 에서 lift_vel_bound=0 → 잠김)
    - 스워브 베이스 휠 6개: {left,right,rear}_wheel_{steer,drive}
      (USD 에 DOF 로 존재하나 collector 용도(고정 스탠드)엔 불필요 → 0 고정 actuator 로 홀드)
    - 총 DOF: 31

센서:
    - cam_head (ZED, head_link2/zed 부착) — collector 수집/관측 대상
    - cam_left_wrist / cam_right_wrist (D405, 각 arm_*_link7 부착)

⚠️ 베이스 고정 방식 (frontier 와 다름):
    upstream FFW_SG2.usd의 `/Root/ffw_sg2_follower/FixedJoint`를 그대로 사용한다.
    body0가 없는 global joint지만 참조 prim의 spawn transform과 함께 합성되므로 로봇을
    월드 원점이 아니라 **요청한 init_state.pos/rot 위치에 고정**한다. 비영점
    `(1.25, -0.75, yaw=30°)` 스파이크와 실제 hall 스폰에서 위치·각도 보존을 확인했다.
    cfg에서 runtime `fix_root_link`를 추가하지 않는다. baked FixedJoint와 runtime joint를
    동시에 사용하거나, FixedJoint를 비활성화한 채 non-rigid wrapper에
    `fix_root_link=True`를 적용하면 중복 고정 또는 `RigidBodyAPI` 예외가 발생한다.

⚠️ actuator API: robotis_lab 원본은 `effort_limit_sim`/`velocity_limit_sim`(최신 Isaac Lab)을
    쓰지만, 이 collector 컨테이너의 Isaac Lab 은 frontier_cfg 와 동일하게 `effort_limit`/
    `velocity_limit`(비접미사) 관례다. 값은 원본 이식, 속성명만 컨테이너 관례로 맞췄다.

⚠️ init_state = 2026-10-04 실제 ffw-SNPR48A1048 정지 자세 19축 측정값.
    카메라·home·URDF 범위는 real_robot_20261004.json을 단일 기준으로 사용한다.
    ROS 제어가 시작된 뒤에는 관절을 텔레포트하지 않는다.

사용법 (collector robot-agnostic 계약 — mode_utils.load_robot_cfg 가 동적 로드):
    from ffw_sg2_cfg import FFW_SG2_CFG, build_camera_cfgs, SELF_COLLISION_FILTER_GROUPS
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg
from real_robot_alignment import (INITIAL_POSITIONS, JOINT_LIMITS, PROFILE_SHA256, camera_configs,
                                  configure_spawned_robot, check_positions, validate_collection_contract)


# ============================================================
# 로봇 USD 경로 (컨테이너 bind-mount 경로 — collector.yaml robot.usd 가 override 가능)
# ============================================================
FFW_SG2_USD_PATH = "/workspace/frontier_simulation/source/isaac_sim/robot/ffw_sg2/FFW_SG2.usd"

# FFW gripper 규약: 0.0=open, 1.0=close (USD upper≈1.1rad, Cyclo grasp threshold=0.85rad).
RIGHT_GRIPPER_CLOSED_POS = 1.0
# ============================================================
# init(home) 자세
#
# 실제 정지 자세를 관절 이름으로 적용. 별도의 과거 home/관측 자세로 덮어쓰지 않는다.
# ============================================================
BIMANUAL_HOME_JOINT_POS = {name: value for name, value in INITIAL_POSITIONS.items()
                           if name.startswith("arm_")}
LEFT_ARM_OBSERVATION_JOINT_POS = {name: value for name, value in BIMANUAL_HOME_JOINT_POS.items()
                                if name.startswith("arm_l_")}
_HOME_JOINT_POS = {
    **INITIAL_POSITIONS,
    # Slave gripper links obey the USD linkage; only masters are robot observations.
    **{f"gripper_{side}_joint{idx}": 0.0 for side in ("l", "r") for idx in range(2, 5)},
    **{f"{side}_wheel_{kind}": 0.0 for side in ("left", "right", "rear") for kind in ("steer", "drive")},
}


# ============================================================
# Articulation Configuration
# ============================================================
FFW_SG2_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=FFW_SG2_USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,             # robotis_lab 원본과 동일(팔 sag 방지)
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=1,
            # 베이스 고정은 upstream USD의 baked FixedJoint 단일 메커니즘이 담당한다.
        ),
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),                  # collector 가 스폰 시 버튼 앞 pose 로 override
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos=dict(_HOME_JOINT_POS),
        joint_vel={".*": 0.0},
    ),
    actuators={
        # 수직 lift (cyclo lift_vel_bound=0 → 명령 안 오면 이 자세 유지)
        "lift": ImplicitActuatorCfg(
            joint_names_expr=["lift_joint"],
            velocity_limit=0.2,
            effort_limit=1000000.0,
            stiffness=10000.0,
            damping=100.0,
        ),
        # 양팔 DY_80 (joint1-2)
        "DY_80": ImplicitActuatorCfg(
            joint_names_expr=["arm_l_joint[1-2]", "arm_r_joint[1-2]"],
            velocity_limit=4.8,
            effort_limit=61.4,
            stiffness=600.0,
            damping=30.0,
        ),
        # 양팔 DY_70 (joint3-6)
        "DY_70": ImplicitActuatorCfg(
            joint_names_expr=["arm_l_joint[3-6]", "arm_r_joint[3-6]"],
            velocity_limit=4.8,
            effort_limit=31.7,
            stiffness=600.0,
            damping=20.0,
        ),
        # 양팔 DP-42 (joint7)
        "DP-42": ImplicitActuatorCfg(
            joint_names_expr=["arm_l_joint7", "arm_r_joint7"],
            velocity_limit=4.8,
            effort_limit=5.1,
            stiffness=200.0,
            damping=3.0,
        ),
        # 그리퍼 master (joint1)
        "gripper_master": ImplicitActuatorCfg(
            joint_names_expr=["gripper_l_joint1", "gripper_r_joint1"],
            velocity_limit=2.2,
            effort_limit=30.0,
            stiffness=100.0,
            damping=4.0,
        ),
        # 그리퍼 slave (joint2-4)
        "gripper_slave": ImplicitActuatorCfg(
            joint_names_expr=["gripper_l_joint[2-4]", "gripper_r_joint[2-4]"],
            effort_limit=20.0,
            stiffness=2.0,
            damping=0.5,
        ),
        # 헤드 pan/tilt
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_joint1", "head_joint2"],
            velocity_limit=2.0,
            effort_limit=30.0,
            stiffness=150.0,
            damping=3.0,
        ),
        # 스워브 휠 — 사용 안 함(고정 스탠드). 0 자세 stiff 홀드로 미구성 경고 제거 + jitter 방지.
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_(steer|drive)"],
            velocity_limit=1.0,
            effort_limit=100.0,
            stiffness=1000.0,
            damping=100.0,
        ),
    },
)


# ============================================================
# 관절 그룹 (참조용 — robot_interface.yaml joints 목록과 일치해야 함)
# ============================================================
JOINT_GROUPS = {
    "arm_r": [f"arm_r_joint{idx}" for idx in range(1, 8)],
    "arm_l": [f"arm_l_joint{idx}" for idx in range(1, 8)],
    "gripper_r": [f"gripper_r_joint{idx}" for idx in range(1, 5)],
    "gripper_l": [f"gripper_l_joint{idx}" for idx in range(1, 5)],
    "head": ["head_joint1", "head_joint2"],
    "lift": ["lift_joint"],
}


# ============================================================
# 자기충돌 필터 그룹 (robot-identity; mode_utils.apply_self_collision_filters 가 읽어 적용).
# FFW 는 frontier 스워브 베이스 같은 드라이브트레인 떨림 이슈가 없어 빈 목록.
# (베이스는 USD baked FixedJoint로 고정, 휠은 0 홀드 actuator로 잠김. 팔↔몸체 충돌은 살림.)
# 컨테이너서 휠/팔 자기충돌 jitter 관측 시 여기에 그룹 추가.
# ============================================================
SELF_COLLISION_FILTER_GROUPS = []


# ============================================================
# 카메라 설정 — collector camera_factory 계약: (robot_path) -> {name: CameraCfg}
#
# CameraInfo + optical TF 기준. 손목은 실제 정책의 270° 회전 후 방향으로 렌더한다.
# OpenCV 렌즈 파라미터는 configure_scene()에서 적용한다.
# ============================================================
CAMERA_CONFIGS = camera_configs()

# 데이터 수집·정책 추론 공통 시간축. 60Hz simulation에서 정확히 4 step마다 갱신된다.
CAMERA_UPDATE_HZ = 15.0


def build_camera_cfgs(robot_path="/World/Robot"):
    """CAMERA_CONFIGS → Isaac Lab CameraCfg (collector camera_factory 계약).

    frontier build_camera_cfgs 와 달리 카메라별 offset(pos/rot/convention)을 개별 적용한다
    (모든 카메라는 ROS optical convention 사용). prim_path = robot_path 기준."""
    cfgs = {}
    for name, camera_conf in CAMERA_CONFIGS.items():
        prim_path = f"{robot_path}/{camera_conf['parent_link']}/{camera_conf['prim_name']}"
        width, height = camera_conf["resolution"]
        cfgs[name] = CameraCfg(
            prim_path=prim_path,
            update_period=1.0 / CAMERA_UPDATE_HZ,
            height=height, width=width,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=camera_conf["intrinsic_matrix"], width=width, height=height,
                focal_length=camera_conf["focal_length"],
                clipping_range=camera_conf["clipping_range"],
            ),
            offset=CameraCfg.OffsetCfg(
                pos=camera_conf["offset_pos"],
                rot=camera_conf["offset_rot"],
                convention=camera_conf["convention"],
            ),
        )
    return cfgs


def configure_scene(stage, robot_path):
    """Called after robot/camera spawning and before physics initialization."""
    configure_spawned_robot(stage, robot_path, CAMERA_CONFIGS)


def configure_mobile_cfg(cfg):
    """Opt-in free base; steering positions and wheel velocities have separate drives."""
    cfg.spawn.rigid_props.disable_gravity = False
    cfg.spawn.articulation_props.solver_velocity_iteration_count = 8
    cfg.actuators.pop('wheels')
    cfg.actuators['steering'] = ImplicitActuatorCfg(
        joint_names_expr=['.*_wheel_steer'], velocity_limit=2.0,
        effort_limit=100.0, stiffness=1000.0, damping=100.0)
    cfg.actuators['wheel_drive'] = ImplicitActuatorCfg(
        joint_names_expr=['.*_wheel_drive'], velocity_limit=50.0,
        effort_limit=100.0, stiffness=0.0, damping=100.0)


def configure_mobile_scene(stage, robot_path):
    """Disable only world-anchoring joints in this composed stage, before reset.

    The upstream USD stays untouched. A local rigid 'world' link belongs to the
    moving articulation; it must not be confused with the stage's world anchor.
    """
    from pxr import Usd, UsdPhysics, UsdGeom, UsdShade, PhysxSchema, Gf
    removed = []
    chassis = None
    for prim in list(Usd.PrimRange(stage.GetPrimAtPath(robot_path))):
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName().endswith('_wheel_drive'):
            # Imported wheels have +/-1080 degree stops; driving needs continuous rotation.
            joint = UsdPhysics.RevoluteJoint(prim)
            joint.CreateLowerLimitAttr(float('-inf'))
            joint.CreateUpperLimitAttr(float('inf'))
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName().endswith('_wheel_steer'):
            joint = UsdPhysics.RevoluteJoint(prim)
            joint.CreateLowerLimitAttr(-6.28 * 180.0 / 3.141592653589793)
            joint.CreateUpperLimitAttr(6.28 * 180.0 / 3.141592653589793)
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if bool(body0) != bool(body1):
                joint.CreateJointEnabledAttr(False)
                removed.append(str(prim.GetPath()))
                chassis = stage.GetPrimAtPath((body0 or body1)[0])
    if len(removed) != 1:
        raise RuntimeError(f'Expected one global fixed joint for FFW mobile, found {removed}')
    # A floating articulation on the wrapper lets PhysX choose arm_base_link as
    # its root. Then root-pose writes place the shoulder on the floor and bury
    # the chassis by 1.43 m. Explicitly root the free articulation at the chassis.
    if not chassis or not chassis.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('FFW world anchor must reference a rigid chassis')
    for prim in list(Usd.PrimRange(stage.GetPrimAtPath(robot_path))):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim != chassis:
            settings = [(a.GetName(), a.GetTypeName(), a.Get()) for a in prim.GetAttributes()
                        if a.GetName().startswith('physxArticulation:')]
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            UsdPhysics.ArticulationRootAPI.Apply(chassis)
            PhysxSchema.PhysxArticulationAPI.Apply(chassis)
            for name, type_name, value in settings:
                if value is not None:
                    chassis.CreateAttribute(name, type_name).Set(value)
    # Chassis/steering/wheel meshes overlap inside each module. Preserve all
    # wheel-ground and upper-body collisions while filtering drivetrain internals.
    body_names = {'world'} | {f'{side}_wheel_{kind}_link'
                              for side in ('left', 'right', 'rear') for kind in ('steer', 'drive')}
    bodies = [p for p in Usd.PrimRange(stage.GetPrimAtPath(robot_path))
              if p.GetName() in body_names and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 7:
        raise RuntimeError(f'Expected seven drivetrain bodies, found {[str(p.GetPath()) for p in bodies]}')
    for index, prim in enumerate(bodies):
        relation = UsdPhysics.FilteredPairsAPI.Apply(prim).GetFilteredPairsRel()
        for other in bodies[index+1:]:
            relation.AddTarget(other.GetPath())
    # The stand-only asset disables left/right tire mesh collisions. Give all
    # three drive bodies the same convex tire collider, centered on the axle.
    material = UsdShade.Material.Define(stage, robot_path+'/LeaderTireMaterial')
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(1.0)
    physics_material.CreateDynamicFrictionAttr(1.0)
    physics_material.CreateRestitutionAttr(0.0)
    for body in bodies:
        if not body.GetName().endswith('_wheel_drive_link'):
            continue
        collision_root = stage.GetPrimAtPath(str(body.GetPath())+'/collisions')
        if collision_root:
            collision_root.SetActive(False)
        import math
        tire = UsdGeom.Mesh.Define(stage, str(body.GetPath())+'/LeaderTireCollision')
        segments = 96
        points = [Gf.Vec3f(0.0865*math.cos(2*math.pi*i/segments), y,
                           0.0865*math.sin(2*math.pi*i/segments))
                  for y in (-0.0224, 0.0224) for i in range(segments)]
        faces = [[i, (i+1)%segments, (i+1)%segments+segments, i+segments] for i in range(segments)]
        faces += [list(reversed(range(segments))), list(range(segments,2*segments))]
        tire.CreatePointsAttr(points)
        tire.CreateFaceVertexCountsAttr([len(f) for f in faces])
        tire.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        tire.CreateSubdivisionSchemeAttr('none')
        UsdPhysics.MeshCollisionAPI.Apply(tire.GetPrim()).CreateApproximationAttr('convexHull')
        tire.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        contact = PhysxSchema.PhysxCollisionAPI.Apply(tire.GetPrim())
        contact.CreateContactOffsetAttr(0.001)
        contact.CreateRestOffsetAttr(0.0)
        UsdPhysics.CollisionAPI.Apply(tire.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(tire.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    # The stand-only chassis box reaches z=0.000468 m, below the CAD chassis
    # minimum of 0.005 m. It grounds the chassis while the tires spin. Preserve
    # its XY/top envelope and restore the CAD's 5 mm bottom clearance locally.
    box = stage.GetPrimAtPath(str(chassis.GetPath())+'/collisions/base_mobile_assy/Cube')
    if not box:
        raise RuntimeError('Missing FFW chassis collision box')
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'proxy', 'render', 'guide'])
    extent = bounds.ComputeRelativeBound(box, chassis).ComputeAlignedRange()
    low, high = extent.GetMin(), extent.GetMax()
    low[2] = max(low[2], 0.005)
    UsdPhysics.CollisionAPI(box).CreateCollisionEnabledAttr(False)
    mobile_box = UsdGeom.Cube.Define(stage, str(chassis.GetPath())+'/LeaderChassisCollision')
    mobile_box.CreateSizeAttr(1.0)
    mobile_box.AddTranslateOp().Set(Gf.Vec3d((low+high)/2))
    mobile_box.AddScaleOp().Set(Gf.Vec3f(high-low))
    mobile_box.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(mobile_box.GetPrim()).CreateCollisionEnabledAttr(True)
    contact = PhysxSchema.PhysxCollisionAPI.Apply(mobile_box.GetPrim())
    contact.CreateContactOffsetAttr(0.001)
    contact.CreateRestOffsetAttr(0.0)
    print(f'[leader] Released composed world anchor: {removed[0]}')


def validate_recorded_joints(names, positions, targets):
    check_positions(names, positions, tolerance=1e-5)
    check_positions(names, targets)

CALIBRATION_METADATA = {"profile": "real_robot_20261004", "sha256": PROFILE_SHA256,
                        "wrist_orientation": "robot_policy_input_270cw",
                        "limits": "live_robot_urdf"}
