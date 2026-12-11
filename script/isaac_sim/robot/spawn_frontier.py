#!/usr/bin/env python3
"""spawn_frontier.py — frontier_prototype 로봇 독립 스폰/검증 (T4 1단계: de-risk).

엘리베이터·ROS2 브리지와 무관하게, frontier_cfg.FRONTIER_CFG 로 로봇을 빈 씬(바닥+조명)에
스폰해 **16-DOF articulation 이 정상 로드되고 home 포즈로 서는지** 부터 확인한다.
114MB USD + ArticulationCfg(액추에이터/관절)를 엘리베이터 씬 통합·L3 ROS2 브리지 전에 검증하는
선행 단계 (PLAN_ros2_controller_bridge.md).

컨테이너 실행:
    ./isaaclab.sh -p robot/spawn_frontier.py                # GUI — 육안 확인
    ./isaaclab.sh -p robot/spawn_frontier.py --headless     # 로드/DOF 만 빠르게 확인
    ./isaaclab.sh -p robot/spawn_frontier.py --spawn-z 0.1  # 바닥 관통/낙하 시 높이 보정
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--spawn-z", type=float, default=0.0,
                    help="로봇 초기 높이(m). 바닥 관통/튐 시 보정")
parser.add_argument("--warmup-steps", type=int, default=60, help="중력 정착 step 수")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys                                              # noqa: E402
from pathlib import Path                                # noqa: E402

import isaaclab.sim as sim_utils                        # noqa: E402
from isaaclab.assets import Articulation                # noqa: E402
from isaaclab.sim import SimulationContext              # noqa: E402

# frontier_cfg 는 source/ 에 있음 — import path 에 추가(컨테이너 절대경로)
ROBOT_DIR = Path("/workspace/frontier_simulation/source/isaac_sim/robot/frontier")
if str(ROBOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROBOT_DIR))
from frontier_cfg import FRONTIER_CFG, JOINT_GROUPS     # noqa: E402

ROBOT_PRIM = "/World/Robot"
SIM_DT = 1.0 / 60.0


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(dt=SIM_DT))
    sim.set_camera_view(eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.6])

    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/ground", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2500.0)
    light_cfg.func("/World/Light", light_cfg)

    # ArticulationCfg 복제 후 prim_path/초기높이만 지정 (FRONTIER_CFG 원본 불변)
    robot_cfg = FRONTIER_CFG.replace(prim_path=ROBOT_PRIM)
    robot_cfg.init_state.pos = (0.0, 0.0, float(args_cli.spawn_z))
    robot = Articulation(robot_cfg)

    sim.reset()   # 이후 robot.data 채워짐(DOF/포즈 조회 가능)

    # ── 중력 정착 (관절은 home 타겟 유지) ──
    for _ in range(args_cli.warmup_steps):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        robot.write_data_to_sim()
        sim.step()
        robot.update(SIM_DT)

    # ── 검증 출력 ──
    names = list(robot.joint_names)
    joint_pos = robot.data.joint_pos[0].tolist()
    default_pos = robot.data.default_joint_pos[0].tolist()
    root_pos = robot.data.root_pos_w[0].tolist()

    print("\n=== Frontier 로봇 스폰 검증 ===")
    print(f"  USD        : {FRONTIER_CFG.spawn.usd_path}")
    print(f"  초기화     : {getattr(robot, 'is_initialized', '?')}")
    print(f"  DOF        : {robot.num_joints} (기대 16)")
    print(f"  바디 수    : {robot.num_bodies}")
    print(f"  루트 월드 pos(정착): ({root_pos[0]:.3f}, {root_pos[1]:.3f}, {root_pos[2]:.3f})")
    print("  그룹 매칭(이름 기준):")
    for group, members in JOINT_GROUPS.items():
        found = [member for member in members if member in names]
        flag = "" if len(found) == len(members) else "  ← 누락!"
        print(f"    {group:9s}: {len(found)}/{len(members)}{flag}")
    worst_idx = max(range(len(names)),
                    key=lambda idx: abs(joint_pos[idx] - default_pos[idx]))
    print(f"  home 대비 최대 관절 오차: {names[worst_idx]} "
          f"{abs(joint_pos[worst_idx] - default_pos[worst_idx]):.4f} rad "
          f"(클면 자세 무너짐/액추에이터 약함 의심)")
    print(f"  관절 이름  : {names}")
    if robot.num_joints != 16:
        print("  [WARN] DOF != 16 — cfg/USD 관절 수 불일치 확인 필요")
    print("=== 창에서 로봇이 home 포즈로 안정적으로 서 있는지 육안 확인 (Ctrl+C 종료) ===\n")

    # ── 라이브: 팔/조향/헤드를 home 타겟으로 유지 ──
    while simulation_app.is_running():
        robot.set_joint_position_target(robot.data.default_joint_pos)
        robot.write_data_to_sim()
        sim.step()
        robot.update(SIM_DT)

    simulation_app.close()


if __name__ == "__main__":
    main()
