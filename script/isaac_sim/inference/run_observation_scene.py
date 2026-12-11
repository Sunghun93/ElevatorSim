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

**robot-agnostic**: 발행 대상(joints/cameras)은 robot_interface.yaml(사용자 선택), 로봇 정의는
cfg_module. frontier 는 기본값 — 다른 로봇은 --interface/--robot-cfg-module 만 교체.

⚠️ 물리 device=cpu (joint publish GPU 버그 회피; 카메라 렌더는 GPU 유지).
전제: 호스트 `ros2 run rmw_zenoh_cpp rmw_zenohd` 라우터.

실행(Isaac 컨테이너):
    /isaac-sim/python.sh inference/run_observation_scene.py
"""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_FRONTIER_DIR = "/workspace/frontier_simulation/source/isaac_sim/robot/frontier"
_COLLECTOR_UTILS = "/workspace/frontier_simulation/script/isaac_sim/data/collector/utils"
_ELEVATOR_DIR = "/workspace/frontier_simulation/script/isaac_sim/elevator"
_INFERENCE_DIR = "/workspace/frontier_simulation/script/isaac_sim/inference"

parser = argparse.ArgumentParser()
parser.add_argument("--interface", type=str, default=f"{_FRONTIER_DIR}/robot_interface.yaml")
parser.add_argument("--robot-cfg-module", type=str, default=f"{_FRONTIER_DIR}/frontier_cfg.py")
parser.add_argument("--cfg-symbol", type=str, default="FRONTIER_CFG")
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

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.replicator.core as rep                         # noqa: E402
import omni.timeline                                       # noqa: E402
import isaaclab.sim as sim_utils                            # noqa: E402
from isaaclab.assets import Articulation                    # noqa: E402
from isaaclab.sim import SimulationContext                  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension    # noqa: E402
from isaacsim.core.utils.stage import get_current_stage       # noqa: E402

for _path in (_ELEVATOR_DIR, _COLLECTOR_UTILS, _INFERENCE_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)
from config_loader import load_robot_interface              # noqa: E402

# ROS2* 노드 생성 + robot spawn 전에 활성화(검증 순서). 이후 isaac_ros2_graph import 가능.
enable_extension("isaacsim.ros2.bridge")
import isaac_ros2_graph as ros2_graph                       # noqa: E402

ACTION_GRAPH_PRIM = "/World/ROS2ActionBridge"
JOINT_GRAPH_PRIM = "/World/ROS2JointStateBridge"
CAMERA_GRAPH_PRIM = "/World/ROS2CameraBridge"
SIM_DT = 1.0 / 60.0


def load_robot_cfg_and_cameras(cfg_module_path, cfg_symbol, camera_factory_name):
    """cfg_module(.py)에서 ArticulationCfg + camera_factory 동적 로드(로봇 비의존)."""
    module_dir = str(Path(cfg_module_path).parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    module = __import__(Path(cfg_module_path).stem)
    for symbol in (cfg_symbol, camera_factory_name):
        if not hasattr(module, symbol):
            raise SystemExit(f"{cfg_module_path} 에 '{symbol}' 없음")
    return getattr(module, cfg_symbol), getattr(module, camera_factory_name)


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

    robot_cfg, camera_factory = load_robot_cfg_and_cameras(
        args_cli.robot_cfg_module, args_cli.cfg_symbol, args_cli.camera_factory)
    robot_cfg = robot_cfg.replace(prim_path=robot_prim)
    robot_cfg.init_state.pos = (0.0, 0.0, float(args_cli.spawn_z))
    robot = Articulation(robot_cfg)

    # 카메라 prim 스폰(robot_interface 가 고른 것만) + render product.
    all_camera_cfgs = camera_factory(robot_prim)
    camera_specs = []
    for camera in interface.cameras:
        if camera.name not in all_camera_cfgs:
            raise SystemExit(f"camera '{camera.name}' 가 camera_factory 정의에 없음 "
                             f"(가능: {sorted(all_camera_cfgs)})")
        camera_cfg = all_camera_cfgs[camera.name]
        camera_cfg.spawn.func(camera_cfg.prim_path, camera_cfg.spawn)
        render_product = rep.create.render_product(
            camera_cfg.prim_path, (camera_cfg.width, camera_cfg.height))
        camera_specs.append((camera.name, render_product.path, ros2_graph.isaac_raw_topic(camera.name)))

    # articulation_root 는 spawn 직후 USD 에서 확정(ArticulationRootAPI 는 reset 전 존재).
    # 액션 그래프(reset 전)와 joint publish 그래프(reset 후)가 같은 root 를 공유.
    stage = get_current_stage()
    articulation_root = ros2_graph.find_articulation_root(stage, robot_prim)

    # 액션 구독 그래프는 reset **전**(teleop mode_teleop/drive 검증 순서 — ArticulationController 는
    # articulation 을 검색해 바인딩하므로 reset 전 빌드 가능). /isaac/joint_command → 팔 구동.
    if not args_cli.no_action:
        ros2_graph.build_action_subscribe_graph(
            ACTION_GRAPH_PRIM, stage, articulation_root, interface.command_topic, domain_id)

    # 카메라 그래프도 reset **전**(V2a 검증 순서 — 카메라는 articulation physx 뷰와 무관).
    if camera_specs:
        ros2_graph.build_camera_publish_graph(CAMERA_GRAPH_PRIM, camera_specs, domain_id)

    sim.reset()   # articulation physx 뷰 생성 → joint 발행 노드 바인딩 가능

    # joint 발행 그래프는 reset **후**(V1 검증 순서 — 전에 만들면 "not an articulation" 실패).
    if interface.joint_states_source:
        ros2_graph.build_jointstate_publish_graph(
            JOINT_GRAPH_PRIM, stage, articulation_root, interface.joint_states_source, domain_id)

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
        sim.step()
        robot.update(SIM_DT)

    simulation_app.close()


if __name__ == "__main__":
    main()
