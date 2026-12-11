#!/usr/bin/env python3
"""drive_frontier_arm_ros2.py — L3b: drive the prototype ARM from ROS 2 (Zenoh).

Phase 1 goal (PLAN_ros2_controller_bridge.md §5.2, Option ②). Subscribes the
teleop command that the L3a relay publishes — `/isaac/joint_command`
(sensor_msgs/JointState, names = omy_joint1~6) — via Isaac's NATIVE OmniGraph
ROS 2 bridge (C++), and feeds it to an Articulation Controller that targets the
prototype arm joints. No rclpy (Isaac py3.11 has none): the bridge dlopens the
system rmw_zenoh, so Isaac joins frontier_robot's Zenoh graph.

Pipeline:  L100 leader → /arm/arm_controller/joint_trajectory (JointTrajectory)
           → [L3a relay] → /isaac/joint_command (JointState)
           → ROS2SubscribeJointState → IsaacArticulationController → /World/Robot arm

PREREQUISITES (host):
  1. `ros2 run rmw_zenoh_cpp rmw_zenohd`           # router (discovery)
  2. leader bringup + L3a relay running (see PLAN §10)
  3. Launch THIS with the system ROS 2 libs on the loader path so the C++ bridge
     can dlopen rmw_zenoh (env already sets RMW_IMPLEMENTATION/ROS_DOMAIN_ID=30):

     LD_LIBRARY_PATH=/opt/ros/jazzy/lib:$LD_LIBRARY_PATH \
       ./isaaclab.sh -p robot/drive_frontier_arm_ros2.py

NOTE: OmniGraph node/attribute names are Isaac-Sim-version sensitive (5.x uses
the `isaacsim.*` namespace). If a node type/attr errors on first run, paste the
error — the CREATE_NODES / CONNECT block is the only thing that needs adjusting.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--command-topic", type=str, default="/isaac/joint_command",
                    help="JointState 명령 토픽 (L3a 릴레이 출력)")
parser.add_argument("--domain-id", type=int, default=30,
                    help="ROS_DOMAIN_ID (frontier_robot 과 일치, 기본 30)")
parser.add_argument("--spawn-z", type=float, default=0.0,
                    help="로봇 초기 높이(m). 바닥 관통/튐 시 보정")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# Register the ROS graph schemas before Kit opens its first stage.
args_cli.kit_args = f"{args_cli.kit_args} --enable isaacsim.ros2.bridge".strip()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys                                              # noqa: E402
from pathlib import Path                                # noqa: E402

import omni.timeline                                    # noqa: E402
import isaaclab.sim as sim_utils                         # noqa: E402
from isaaclab.assets import Articulation                 # noqa: E402
from isaaclab.sim import SimulationContext               # noqa: E402
from isaacsim.core.utils.stage import get_current_stage   # noqa: E402

ISAAC_SCRIPT_DIR = Path(__file__).resolve().parents[1]
ROBOT_DIR = ISAAC_SCRIPT_DIR.parents[1] / "source/isaac_sim/robot/frontier"
for directory in (ROBOT_DIR, ISAAC_SCRIPT_DIR / "inference"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from isaac_ros2_graph import build_action_subscribe_graph  # noqa: E402
from frontier_cfg import FRONTIER_CFG, JOINT_GROUPS       # noqa: E402

ROBOT_PRIM = "/World/Robot"
GRAPH_PRIM = "/World/ROS2ArmBridge"
SIM_DT = 1.0 / 60.0


def build_ros2_bridge_graph():
    """OmniGraph: OnPlaybackTick → ROS2 Subscribe JointState → Articulation Controller."""
    return build_action_subscribe_graph(
        GRAPH_PRIM, get_current_stage(), ROBOT_PRIM, args_cli.command_topic, args_cli.domain_id
    )


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(dt=SIM_DT))
    sim.set_camera_view(eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.6])

    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/ground", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0)
    light_cfg.func("/World/Light", light_cfg)

    robot_cfg = FRONTIER_CFG.replace(prim_path=ROBOT_PRIM)
    robot_cfg.init_state.pos = (0.0, 0.0, float(args_cli.spawn_z))
    robot = Articulation(robot_cfg)

    build_ros2_bridge_graph()

    sim.reset()                       # applies actuator gains + home targets
    omni.timeline.get_timeline_interface().play()   # OnPlaybackTick starts firing

    print("\n=== L3b: ROS 2 → prototype 팔 구동 ===")
    print(f"  구독 토픽 : {args_cli.command_topic} (JointState)")
    print(f"  DOMAIN_ID : {args_cli.domain_id}")
    print(f"  팔 관절   : {JOINT_GROUPS['arm']}")
    print("  leader 팔을 움직이면 prototype 팔이 따라와야 함 (Ctrl+C 종료)")
    print("  안 움직이면: 라우터/relay 가 떠 있는지, LD_LIBRARY_PATH=/opt/ros/jazzy/lib 인지 확인\n")

    # OmniGraph (C++ bridge) drives the arm; we only advance the sim and refresh
    # state buffers (NO set_joint_position_target — that would fight the graph).
    while simulation_app.is_running():
        sim.step()
        robot.update(SIM_DT)

    simulation_app.close()


if __name__ == "__main__":
    main()
