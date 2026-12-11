#!/usr/bin/env python3
"""run_observation_scene.py — 추론 러너: 액션 구독 + 관측(joint_states + cameras) 한 프로세스.

V3(닫힌 루프): 액션 경로(정책 → 팔 구동)와 관측 경로 V1(joint publish)+V2(camera publish)를
**한 로봇/한 스테이지**에서 합쳐, GR00T 가 액션을 내고 그 결과 관측을 다시 받는 sim-in-the-loop
추론을 한 프로세스로 닫는다. (수집 mode_teleop/mode_auto 와 무관 — 추론 전용 러너.)

  로봇 스폰(cfg_module) → [액션] ROS2SubscribeJointState(/isaac/joint_command) → ArticulationController
                       → [관측] ROS2PublishJointState(/isaac/joint_states, 전체 DOF)
                       → [관측] ROS2CameraHelper×N(/isaac/<name>/image_raw)
  별도 어댑터 프로세스(Isaac py3.11=rclpy 불가 → 분리):
    · relay              : Cyclo JointTrajectory 그룹들 → /isaac/joint_command (액션 입력측)
    · joint_state_splitter: /isaac/joint_states(전체 DOF) → profile별 JointState
    · image_republisher  : /isaac/<name>/image_raw → /camera/.../compressed(jpeg)
  관측-only 검증이 필요하면 --no-action 으로 액션 구독을 끈다(기존 동작).

기본 FFW_SG2의 관절·카메라 토픽은 robot_interface.yaml에 정의된다. 다른 로봇도
--interface, --robot-cfg-module, --cfg-symbol로 인터페이스와 로봇 정의를 지정할 수 있다.

⚠️ 물리 device=cpu (joint publish GPU 버그 회피; 카메라 렌더는 GPU 유지).
전제: 호스트 `ros2 run rmw_zenoh_cpp rmw_zenohd` 라우터.

실행(Isaac 컨테이너):
    /isaac-sim/python.sh inference/run_observation_scene.py
"""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_ISAAC_SCRIPT_DIR = Path(__file__).resolve().parents[1]
_ROBOT_DIR = _ISAAC_SCRIPT_DIR.parents[1] / "source/isaac_sim/robot/ffw_sg2"

parser = argparse.ArgumentParser()
parser.add_argument("--interface", default=str(_ROBOT_DIR / "robot_interface.yaml"))
parser.add_argument("--robot-cfg-module", default=str(_ROBOT_DIR / "ffw_sg2_cfg.py"))
parser.add_argument("--cfg-symbol", default="FFW_SG2_CFG")
parser.add_argument("--camera-factory", type=str, default="build_camera_cfgs")
parser.add_argument("--domain-id", type=int, default=-1, help="-1 이면 robot_interface.yaml 값")
parser.add_argument("--physics-device", type=str, default="cpu",
                    help="cpu 기본 — joint publish 가 GPU 에서 DOF 못 읽는 Isaac 버그 회피")
parser.add_argument("--spawn-z", type=float, default=0.0)
parser.add_argument("--no-action", action="store_true",
                    help="액션 구독(팔 구동) 끄고 관측-only 로 실행 (기본: 액션 ON — 추론 닫힌 루프)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.enable_cameras = True   # 카메라 render product 필수
args_cli.kit_args = (args_cli.kit_args + " --enable isaacsim.ros2.bridge").strip()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.timeline                                       # noqa: E402
import isaaclab.sim as sim_utils                            # noqa: E402
from isaaclab.assets import Articulation                    # noqa: E402
from isaaclab.sim import SimulationContext                  # noqa: E402
from isaaclab.sensors import Camera                          # noqa: E402
from isaacsim.core.utils.stage import get_current_stage       # noqa: E402

for directory in (_ISAAC_SCRIPT_DIR / "elevator", _ISAAC_SCRIPT_DIR / "data/collector/utils"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from config_loader import load_robot_interface              # noqa: E402
from mode_utils import apply_self_collision_filters, load_robot_cfg, reset_robot_to_initial  # noqa: E402
from multifloor_runtime import run_and_close                # noqa: E402
from fixed_base_guard import validate_fixed_root            # noqa: E402
import isaac_ros2_graph as ros2_graph                       # noqa: E402

ACTION_GRAPH_PRIM = "/World/ROS2ActionBridge"
JOINT_GRAPH_PRIM = "/World/ROS2JointStateBridge"
CAMERA_GRAPH_PRIM = "/World/ROS2CameraBridge"
ODOMETRY_GRAPH_PRIM = "/World/ROS2OdometryBridge"
SIM_DT = 1.0 / 60.0


def main():
    interface = load_robot_interface(args_cli.interface)
    robot_prim = interface.prim_path
    domain_id = args_cli.domain_id if args_cli.domain_id >= 0 else interface.domain_id

    sim = SimulationContext(sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.physics_device))
    sim.set_camera_view(eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.6])

    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/ground", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0)
    light_cfg.func("/World/Light", light_cfg)

    robot_cfg, camera_factory, collision_filters = load_robot_cfg(
        args_cli.robot_cfg_module, args_cli.cfg_symbol, args_cli.camera_factory)
    robot_cfg = robot_cfg.replace(prim_path=robot_prim)
    robot_cfg.init_state.pos = (0.0, 0.0, float(args_cli.spawn_z))
    robot = Articulation(robot_cfg)

    stage = get_current_stage()
    apply_self_collision_filters(stage, robot_prim, collision_filters)
    all_camera_cfgs = camera_factory(robot_prim) if camera_factory else {}
    cameras = {}
    for camera in interface.cameras:
        if camera.name not in all_camera_cfgs:
            raise ValueError(f"Camera {camera.name!r} missing from cfg; available: {sorted(all_camera_cfgs)}")
        # Camera applies the calibrated translation and optical-frame orientation.
        cameras[camera.name] = Camera(cfg=all_camera_cfgs[camera.name].replace(data_types=["rgb"]))

    robot_module = getattr(camera_factory, "_collector_robot_module", None)
    configure_scene = getattr(robot_module, "configure_scene", None)
    if configure_scene is not None:
        configure_scene(stage, robot_prim)
    articulation_root = ros2_graph.find_articulation_root(stage, robot_prim)

    # Bind the action subscriber to the spawned articulation before physics starts.
    if not args_cli.no_action:
        ros2_graph.build_action_subscribe_graph(
            ACTION_GRAPH_PRIM, stage, articulation_root, interface.command_topic, domain_id)

    sim.reset()
    reset_robot_to_initial(robot)
    camera_specs = [
        (name, sensor.render_product_paths[0], ros2_graph.isaac_raw_topic(name))
        for name, sensor in cameras.items()
    ]
    if camera_specs:
        ros2_graph.build_camera_publish_graph(CAMERA_GRAPH_PRIM, camera_specs, domain_id)

    # joint 발행 그래프는 reset **후**(V1 검증 순서 — 전에 만들면 "not an articulation" 실패).
    if interface.joint_states_source:
        ros2_graph.build_jointstate_publish_graph(
            JOINT_GRAPH_PRIM, stage, articulation_root, interface.joint_states_source, domain_id)

    reference_pose = None
    if interface.odometry is not None:
        if not robot.is_fixed_base:
            raise RuntimeError("fixed_base odometry requires a physically fixed articulation")
        reference_pose = robot.data.root_state_w[0, :7].tolist()
        ros2_graph.build_fixed_odometry_graph(ODOMETRY_GRAPH_PRIM, interface.odometry, domain_id)

    omni.timeline.get_timeline_interface().play()

    print("\n=== 추론 러너 (액션 구독 + 관측 발행) ===")
    print(f"  interface  : {args_cli.interface}")
    print(f"  artic root : {articulation_root}")
    print(f"  물리 device: {args_cli.physics_device}  |  DOMAIN_ID: {domain_id}")
    if args_cli.no_action:
        print("  action     : (--no-action) 구독 안 함 — 관측-only")
    else:
        print(f"  action     : {interface.command_topic} 구독 → 팔 구동 (relay 별도 기동 필요)")
    print(f"  joints     : {interface.joint_states_source} (전체 DOF) → splitter → 그룹 토픽")
    print("  cameras    :")
    for name, _, raw_topic in camera_specs:
        print(f"    {name:10s} → {raw_topic} → republisher → /compressed")
    print("  어댑터(별도): inference/joint_state_splitter.py, inference/image_republisher.py,")
    print("               data/collector/bridge/joint_trajectory_to_joint_state_relay.py (Ctrl+C 종료)\n")

    while simulation_app.is_running():
        if reference_pose is not None:
            pose = validate_fixed_root(robot.data.root_state_w[0].tolist(), reference_pose)
            ros2_graph.update_fixed_odometry_pose(ODOMETRY_GRAPH_PRIM, pose)
        sim.step()
        robot.update(SIM_DT)


if __name__ == "__main__":
    run_and_close(main, simulation_app, clear_context=args_cli.headless)
