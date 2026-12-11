"""
Frontier Prototype 로봇 Isaac Lab Asset Configuration
======================================================

로봇 구조:
    - 4륜 독립 조향 AMR (steering × 4 + wheel × 4)
    - 팬-틸트 헤드 (neck + head)
    - 6-DOF 매니퓰레이터 (omy_joint1~6)
    - 총 DOF: 16

센서:
    - Camera 9개 (mono×4, stereo×2, head×1, belly×1, wrist×1)
    - LiDAR 3개 (2D front/back, 3D)
    - IMU 1개

사용법:
    from frontier_cfg import (
        FRONTIER_CFG, JOINT_GROUPS, ARM_HOME, IMU_CFG,
        build_camera_cfgs, create_all_lidars, sync_lidars,
    )
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg, ImuCfg


# ============================================================
# 로봇 USD 경로 (환경에 맞게 수정)
# ============================================================
FRONTIER_USD_PATH = "/workspace/frontier_simulation/source/isaac_sim/robot/frontier/frontier_prototype.usd"


# ============================================================
# Articulation Configuration
# ============================================================
FRONTIER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=FRONTIER_USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            disable_gravity=False,
            max_linear_velocity=10.0,
            max_angular_velocity=10.0,
            max_depenetration_velocity=5.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # True: USD 원래값(enabledSelfCollisions=True) 복구. PhysX 가 joint 으로
            # 직접 연결된 부모-자식 링크 쌍은 자동 제외하므로 "URDF→USD 인접 joint 간섭"은
            # 켜도 안 부딪힘. 반면 omy_link2~6 ↔ torso_link/body_link(서로 비-인접)는 충돌
            # → 팔이 토르소/몸체를 관통하지 않음(수집·추론 현실성 확보). torso/body 콜라이더는
            # USD 에 convexDecomposition 으로 이미 존재. ⚠️ 켠 뒤 home/리셋에서 proximal 쌍
            # (omy_link1↔torso 등, MoveIt ACM 예외와 동일)이 미세 관통하면 전역 OFF 로 되돌리지
            # 말고 그 쌍만 FilteredPairsAPI 로 필터링할 것(filter 는 self-collision ON 에서만 유효).
            enabled_self_collisions=True,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "steering_front_left_joint": 0.0,
            "steering_front_right_joint": 0.0,
            "steering_rear_left_joint": 0.0,
            "steering_rear_right_joint": 0.0,
            "wheel_front_left_joint": 0.0,
            "wheel_front_right_joint": 0.0,
            "wheel_rear_left_joint": 0.0,
            "wheel_rear_right_joint": 0.0,
            "neck_link_joint": 0.0,
            "head_link_joint": 0.0,
            # 🔴 arm home = robot 측 arm_home.yaml(frontier_robot_bringup, 실측 bag 유래) 유래값.
            #   이 값들이 default_joint_pos(init/warmup 자세)가 된다. 단일출처=arm_home.yaml.
            #   ※ 이력: 구 auto(frontier MoveIt) 백엔드에선 _home_reached() 가 이 default 와 관절
            #     비교(home_tol_rad)를 해서 반올림값 금지가 필수였다. 현 auto 는 cyclo MoveL 백엔드로
            #     바뀌어 home 판정이 **EE pose 기반**(mode_auto._home_reached / MotionSpec.home_pos_tol)
            #     이라 관절 정밀일치 요구는 해소. (frontier 는 현재 collector 기본 로봇 아님 — FFW_SG2
            #     로 교체. PLAN_ffw_sg2_cyclo_movel.md 참조.)
            "omy_joint1": -0.001798,
            "omy_joint2": -1.577268,
            "omy_joint3": 2.632287,
            "omy_joint4": -1.178097,
            "omy_joint5": 1.688433,
            "omy_joint6": 0.062965,
        },
        joint_vel={".*": 0.0},
    ),
    # effort_limit = 모터 Stall Torque(Nm) × 기어비
    # stiffness/damping = USD Natural Frequency 기반
    actuators={
        "steering": ImplicitActuatorCfg(
            joint_names_expr=["steering_.*_joint"],
            effort_limit=24.1,      # 9.9Nm × 2.43 기어비
            velocity_limit=3.14,
            stiffness=1000.0,
            damping=100.0,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=["wheel_.*_joint"],
            effort_limit=18.0,
            velocity_limit=20.0,
            stiffness=0.0,
            damping=50.0,
        ),
        "head": ImplicitActuatorCfg(
            joint_names_expr=["neck_link_joint", "head_link_joint"],
            effort_limit=30.0,
            velocity_limit=2.0,
            stiffness=500.0,
            damping=100.0,
        ),
        "DY_80": ImplicitActuatorCfg(
            joint_names_expr=["omy_joint[1-2]"],
            effort_limit=61.4,
            velocity_limit=6.0,
            stiffness=2400.0,
            damping=60.0,
        ),
        "DY_70": ImplicitActuatorCfg(
            joint_names_expr=["omy_joint[3-6]"],
            effort_limit=31.7,
            velocity_limit=6.0,
            stiffness=1200.0,
            damping=30.0,
        ),
    },
)


# ============================================================
# Self-collision 필터 그룹 (robot-identity, robot-agnostic 코드가 읽어 적용)
#
# enabled_self_collisions=True 면 팔↔torso/body 충돌은 살아나지만, 드라이브트레인
# (섀시 body_link + 조향 4 + 바퀴 4)은 하나의 강체 묶음이라 서로 충돌하면 안 된다.
# PhysX 는 joint 으로 직결된 쌍(body↔steering, steering↔wheel)만 자동 제외하므로, 그 외
# 비-인접 쌍(body↔wheel, wheel↔wheel, steering↔steering, cross-corner)이 관통 해소력으로
# 베이스 전체를 떨게 하고 자리에서 밀어낸다. 아래 그룹 내 **모든 쌍**의 자기충돌을 끈다.
#
# 규약: 각 그룹 = 서로 자기충돌 끌 링크 이름 목록(robot_prim 하위). 공용 코드
#   (mode_teleop.apply_self_collision_filters)가 sim.reset 전에 FilteredPairsAPI 로 적용.
# ⚠️ 그룹에 omy_*/torso_link 를 넣지 말 것 — 넣으면 팔↔몸체 충돌까지 꺼져 관통이 되살아난다.
#    wheel↔바닥(환경) 충돌은 영향 없음(필터는 명시한 링크 쌍에만 한정).
SELF_COLLISION_FILTER_GROUPS = [
    [
        "body_link",
        "steering_front_left_link", "steering_front_right_link",
        "steering_rear_left_link", "steering_rear_right_link",
        "wheel_front_left_link", "wheel_front_right_link",
        "wheel_rear_left_link", "wheel_rear_right_link",
    ],
]


# ============================================================
# 관절 그룹
# ============================================================
JOINT_GROUPS = {
    "steering": [
        "steering_front_left_joint", "steering_front_right_joint",
        "steering_rear_left_joint", "steering_rear_right_joint",
    ],
    "wheels": [
        "wheel_front_left_joint", "wheel_front_right_joint",
        "wheel_rear_left_joint", "wheel_rear_right_joint",
    ],
    "head": ["neck_link_joint", "head_link_joint"],
    "arm": [
        "omy_joint1", "omy_joint2", "omy_joint3",
        "omy_joint4", "omy_joint5", "omy_joint6",
    ],
}

# arm home = arm_home.yaml(frontier_robot_bringup, 실측) 단일출처와 일치(init_state 와 동일값).
ARM_HOME = {
    "omy_joint1": -0.001798, "omy_joint2": -1.577268, "omy_joint3": 2.632287,
    "omy_joint4": -1.178097, "omy_joint5": 1.688433, "omy_joint6": 0.062965,
}


# ============================================================
# 카메라 설정
#
# 센서 스펙:
#   mono 전방/좌/우: CAMERA_RE-26OC w/2.0mm, H105.5°
#   mono 후방:       XCG1732-V1.0,           H120°
#   depth center:    Gemini 336L,            H90°
#   RGB stereo:      Gemini 336L,            H94°
#   head/belly:      D435i (640×480),        H≈55.7~55.8° (intrinsics-fit)
#   wrist:           D405  (640×480),        H≈78.7°      (intrinsics-fit)
#
# orientation:
#   optical_link 부착 카메라: (0, 1, 0, 0) — ROS→USD X축 180° 회전
#   head/belly/wrist:        (0, 1, 0, 0) — optical_frame 기준
# ============================================================
CAMERA_CONFIGS = {
    "cam_mono_left": {
        "parent_link": "body_link/camera_mono_left_link/camera_mono_left_optical_link",
        "prim_name": "mono_left_camera",
        "focal_length": 2.0, "horizontal_aperture": 5.27,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_mono_center": {
        "parent_link": "body_link/camera_mono_front_link/camera_mono_front_optical_link",
        "prim_name": "mono_center_camera",
        "focal_length": 2.0, "horizontal_aperture": 5.27,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_mono_right": {
        "parent_link": "body_link/camera_mono_right_link/camera_mono_right_optical_link",
        "prim_name": "mono_right_camera",
        "focal_length": 2.0, "horizontal_aperture": 5.27,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_mono_back": {
        "parent_link": "body_link/camera_mono_back_link/camera_mono_back_optical_link",
        "prim_name": "mono_back_camera",
        "focal_length": 2.0, "horizontal_aperture": 6.93,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_depth_center": {
        "parent_link": "body_link/camera_stereo_front_depth_link/camera_stereo_front_depth_optical_link",
        "prim_name": "depth_center_camera",
        "focal_length": 2.0, "horizontal_aperture": 4.0,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_rgb_stereo": {
        "parent_link": "body_link/camera_stereo_front_depth_link/camera_stereo_front_rgb_link/camera_stereo_front_rgb_optical_link",
        "prim_name": "rgb_stereo_camera",
        "focal_length": 2.0, "horizontal_aperture": 4.29,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_head": {
        # D435i @640×480: fx=605.21, fy=604.92 → H-FOV≈55.7°, V-FOV≈43.3°
        "parent_link": "cam_top_link/cam_top_color_frame/cam_top_color_optical_frame",
        "prim_name": "head_camera",
        "focal_length": 2.0, "horizontal_aperture": 2.115,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_belly": {
        # D435i @640×480: fx=604.42, fy=604.11 → H-FOV≈55.8°, V-FOV≈43.3°
        "parent_link": "cam_belly_link/cam_belly_color_frame/cam_belly_color_optical_frame",
        "prim_name": "belly_camera",
        "focal_length": 2.0, "horizontal_aperture": 2.118,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
    "cam_wrist": {
        # D405 @640×480: fx=390.07, fy=389.46 → H-FOV≈78.7°, V-FOV≈63.3°
        "parent_link": "cam_wrist_link/cam_wrist_color_frame/cam_wrist_color_optical_frame",
        "prim_name": "wrist_camera",
        "focal_length": 2.0, "horizontal_aperture": 3.281,
        "clipping_range": (0.01, 100.0), "resolution": (640, 480),
        "translation": (0.0, 0.0, 0.0), "orientation": (0.0, 1.0, 0.0, 0.0),
    },
}


# ============================================================
# IMU
# ============================================================
IMU_CFG = ImuCfg(
    prim_path="{ENV_REGEX_NS}/Robot/body_link/imu_link",
    update_period=0.005,
    offset=ImuCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
    ),
)


# ============================================================
# LiDAR
#
# 센서 스펙:
#   2D: Coin-D4        (360°, 0.9°, 0.05~12m)
#   3D: Vanjee WLR-722 (360°, 32ch, 0.2~30m)
#
# 커스텀 프로파일은 Isaac Sim 시작 전에
# /isaac-sim/extscache/omni.sensors.nv.common-*/data/lidar/ 에 복사 필요
# (create_all_lidars가 자동 복사 시도하지만 런타임 복사는 안 될 수 있음)
# ============================================================
LIDAR_LINKS = {
    "lidar_2d_front": "body_link/lidar_2d_front_link",
    "lidar_2d_back":  "body_link/lidar_2d_back_link",
    "lidar_3d":       "body_link/lidar_3d_link",
}

LIDAR_PROFILES = {
    "lidar_2d_front": "/workspace/frontier_simulation/source/isaac_sim/robot/frontier/sensor/Coin_D4.json",
    "lidar_2d_back":  "/workspace/frontier_simulation/source/isaac_sim/robot/frontier/sensor/Coin_D4.json",
    "lidar_3d":       "/workspace/frontier_simulation/source/isaac_sim/robot/frontier/sensor/Vanjee_WLR722.json",
}

# 커스텀 프로파일을 못 찾을 때 사용할 내장 대체 config
_LIDAR_FALLBACK = {
    "lidar_2d_front": "Example_Rotary_2D",
    "lidar_2d_back":  "Example_Rotary_2D",
    "lidar_3d":       "Example_Rotary",
}


# ============================================================
# 센서 유틸리티 함수
# ============================================================

def build_camera_cfgs(robot_path="/World/Robot"):
    """CAMERA_CONFIGS → Isaac Lab CameraCfg 변환."""
    cfgs = {}
    for name, cc in CAMERA_CONFIGS.items():
        prim_path = f"{robot_path}/{cc['parent_link']}/{cc['prim_name']}"
        res = cc.get("resolution", (640, 480))
        cfgs[name] = CameraCfg(
            prim_path=prim_path,
            update_period=0.1,
            height=res[1], width=res[0],
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=cc["focal_length"],
                horizontal_aperture=cc["horizontal_aperture"],
                clipping_range=cc["clipping_range"],
            ),
            offset=CameraCfg.OffsetCfg(
                pos=cc["translation"],
                rot=(1.0, 0.0, 0.0, 0.0),
                convention="ros",
            ),
        )
    return cfgs


def create_all_lidars(stage, robot_prim_path="/World/Robot"):
    """RTX LiDAR 생성 + annotator 등록. /World/ 아래에 생성."""
    import os
    import shutil
    import glob
    from pxr import Gf
    import omni.kit.commands
    import omni.replicator.core as rep

    # Isaac Sim 내장 LiDAR 디렉토리
    lidar_dirs = glob.glob("/isaac-sim/extscache/omni.sensors.nv.common-*/data/lidar")
    lidar_dir = lidar_dirs[0] if lidar_dirs else None

    # 커스텀 프로파일 자동 복사 시도
    if lidar_dir:
        copied = set()
        for src_path in LIDAR_PROFILES.values():
            basename = os.path.basename(src_path)
            if basename not in copied and os.path.isfile(src_path):
                dst = os.path.join(lidar_dir, basename)
                if not os.path.exists(dst):
                    shutil.copy2(src_path, dst)
                    print(f"  [LiDAR] copied {basename} → {lidar_dir}")
                copied.add(basename)

    # config name 결정 (커스텀 → fallback)
    def get_config_name(name):
        src = LIDAR_PROFILES.get(name, "")
        basename = os.path.splitext(os.path.basename(src))[0]
        if lidar_dir and os.path.isfile(os.path.join(lidar_dir, basename + ".json")):
            return basename
        return _LIDAR_FALLBACK.get(name, "Example_Rotary")

    lidars = {}
    for name, link in LIDAR_LINKS.items():
        sensor_path = "/World/" + name
        parent_link = f"{robot_prim_path}/{link}"
        config_name = get_config_name(name)

        existing = stage.GetPrimAtPath(sensor_path)
        if existing.IsValid():
            stage.RemovePrim(sensor_path)

        try:
            result, prim = omni.kit.commands.execute(
                "IsaacSensorCreateRtxLidar", path=sensor_path, parent=None,
                config=config_name,
                translation=Gf.Vec3d(0, 0, 0), orientation=Gf.Quatd(1, 0, 0, 0),
            )
            rp = rep.create.render_product(sensor_path, (1, 1))
            ann = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
            ann.attach([rp])
            lidars[name] = {
                "annotator": ann,
                "sensor_path": sensor_path,
                "parent_link": parent_link,
            }
            print(f"  [{name}] OK → {sensor_path} (config={config_name})")
        except Exception as e:
            print(f"  [{name}] FAILED: {e}")

    print(f"Total: {len(lidars)} LiDARs created")
    return lidars


def sync_lidars(stage, lidars):
    """매 프레임 호출 — LiDAR prim 위치를 parent link에 동기화."""
    from pxr import UsdGeom, Gf
    xf_cache = UsdGeom.XformCache()
    for name, lidar in lidars.items():
        parent = stage.GetPrimAtPath(lidar["parent_link"])
        sensor = stage.GetPrimAtPath(lidar["sensor_path"])
        if not parent.IsValid() or not sensor.IsValid():
            continue
        world_tf = xf_cache.GetLocalToWorldTransform(parent)
        t = world_tf.ExtractTranslation()
        r = world_tf.ExtractRotation()
        quat = r.GetQuat()

        xformable = UsdGeom.Xformable(sensor)
        if "xform_ops" not in lidar:
            xformable.ClearXformOpOrder()
            t_op = xformable.AddTranslateOp()
            r_op = xformable.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
            lidar["xform_ops"] = (t_op, r_op)
        else:
            t_op, r_op = lidar["xform_ops"]

        t_op.Set(Gf.Vec3d(t[0], t[1], t[2]))
        r_op.Set(Gf.Quatd(
            quat.GetReal(),
            quat.GetImaginary()[0],
            quat.GetImaginary()[1],
            quat.GetImaginary()[2],
        ))