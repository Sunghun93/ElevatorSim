"""mode_utils.py — collector 모드 공통 유틸(단일 출처).

세 모드(mode_teleop / mode_auto / mode_inference)가 **상속 대신 공통으로 사용**하는
무상태 헬퍼·상수 모음. (상속 → 합성 리팩터. 모드 구조 = utils/MODES.md.)

공통 상수·순수 함수 + 공유 *상태* 를 묶는 RobotSession 클래스(로봇·카메라·레코더·캡처·
에피소드 리셋)를 담는다. 세 모드는 RobotSession 을 **보유(합성)** 해 코어 계약을 위임 구현한다.

⚠️ AppLauncher 기동 후 import (omni/pxr/isaacsim/isaaclab 의존).
"""
import importlib.util
import copy
import math
import random
import sys
from datetime import datetime
from pathlib import Path

import omni.graph.core as og
from pxr import Gf, Sdf, UsdPhysics

from isaaclab.assets import Articulation as RobotArticulation
from isaaclab.sensors import Camera

from capture_timing import advance_cameras_and_check_due
from episode_recorder import EpisodeRecorder                # (utils dir = sys.path)


ROBOT_PRIM = "/World/Robot"
ARM_BRIDGE_GRAPH = "/World/ROS2ArmBridge"


def load_robot_cfg(cfg_module, cfg_symbol, camera_factory_name):
    """collector.yaml 의 robot.cfg_module(.py)을 동적 로드 → (ArticulationCfg, camera_factory).

    **robot-agnostic**: frontier 외 로봇도 같은 계약을 따르는 자기 `*_cfg.py` 를 가리키면 됨
    (모듈은 `cfg_symbol`=ArticulationCfg, `camera_factory_name`=(prim_path)->{name:CameraCfg}
    함수를 노출). 이 수집 코드가 frontier_cfg 를 직접 import 하지 않게 해 frontier 비의존을 달성.
    camera_factory_name 이 빈값이면 camera_factory=None(카메라 정의 없는 로봇).
    ⚠️ isaaclab cfg(ArticulationCfg/CameraCfg) 의존 → AppLauncher 기동 후 호출."""
    module_path = Path(cfg_module)
    if not module_path.exists():
        raise SystemExit(f"robot.cfg_module 없음: {module_path}")
    module_dir = str(module_path.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)   # 모듈의 sibling import(같은 폴더) 해결
    spec = importlib.util.spec_from_file_location(module_path.stem, str(module_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, cfg_symbol):
        raise SystemExit(f"{module_path.name} 에 cfg_symbol '{cfg_symbol}' 없음")
    robot_cfg = getattr(module, cfg_symbol)
    camera_factory = None
    if camera_factory_name:
        if not hasattr(module, camera_factory_name):
            raise SystemExit(f"{module_path.name} 에 camera_factory '{camera_factory_name}' 없음")
        camera_factory = getattr(module, camera_factory_name)
        camera_factory._collector_robot_module = module
    # 선택: 자기충돌 필터 그룹(robot-identity). 없는 로봇이면 빈 목록(무필터).
    self_collision_filter_groups = getattr(module, "SELF_COLLISION_FILTER_GROUPS", [])
    return robot_cfg, camera_factory, self_collision_filter_groups


def apply_self_collision_filters(stage, robot_prim, filter_groups):
    """그룹 내 **모든 링크 쌍**의 자기충돌을 UsdPhysics.FilteredPairsAPI 로 끈다.

    robot-agnostic: 어떤 쌍을 끌지는 로봇 cfg(SELF_COLLISION_FILTER_GROUPS)가 소유하고,
    이 함수는 일반 적용만 한다. enabled_self_collisions=True 로 팔↔몸체 충돌은 살리되
    드라이브트레인 내부 충돌(베이스 떨림·드리프트 원인)만 제거하는 용도.

    ⚠️ sim.reset(=PhysX 가 articulation 파싱) **전에** 호출해야 반영된다. 필터는 명시한
       링크 쌍에만 적용되므로 wheel↔바닥 등 환경 충돌은 그대로 유지된다.
    """
    applied = 0
    for group in filter_groups:
        link_paths = [f"{robot_prim}/{name}" for name in group]
        for idx_a, path_a in enumerate(link_paths):
            prim_a = stage.GetPrimAtPath(path_a)
            if not prim_a.IsValid():
                print(f"  ⚠️ self-collision 필터: prim 없음 → {path_a} (건너뜀)")
                continue
            filtered_api = UsdPhysics.FilteredPairsAPI.Apply(prim_a)
            rel = filtered_api.GetFilteredPairsRel()
            existing = set(rel.GetTargets())
            for path_b in link_paths[idx_a + 1:]:
                target = Sdf.Path(path_b)
                if target not in existing:
                    rel.AddTarget(target)
                    applied += 1
    if applied:
        print(f"=== self-collision 필터 {applied} 쌍 적용(드라이브트레인 내부 충돌 제외) ===")
    return applied


def hold_robot(robot):
    """로봇을 home(기본 관절 타겟)으로 유지. warmup 정착용 — sim.step 직전 호출(write).
    메인 루프에서는 팔을 ROS2 브리지가 구동하므로 호출하지 않는다(--no-arm-bridge 디버그 제외)."""
    if robot is not None:
        robot.set_joint_position_target(robot.data.default_joint_pos)
        robot.write_data_to_sim()


def compute_spawn_pose(hall_geo, standoff, lateral, yaw_deg):
    """(hall_pos, hall_axis)+(standoff,lateral,yaw_deg) → (pos(x,y,z), quat(w,x,y,z), yaw_rad).

    법선(hall_axis) 방향으로 standoff 만큼 띄우고, 버튼 향하는 방향(법선 반대) 기준
    오른쪽(+)/왼쪽(-) 으로 lateral 만큼 측면 이동. yaw_deg=None → 버튼 향함(auto-face).
    초기 스폰과 리셋 재스폰이 공유하는 순수 함수(기존 spawn() 인라인 식과 동일 — 회귀 없음)."""
    hall_pos, hall_axis = hall_geo[0], hall_geo[1]
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    facing = Gf.Vec3d(-hall_axis[0], -hall_axis[1], -hall_axis[2])
    right = Gf.Cross(facing, world_up).GetNormalized()
    robot_x = hall_pos[0] + hall_axis[0] * standoff + right[0] * lateral
    robot_y = hall_pos[1] + hall_axis[1] * standoff + right[1] * lateral
    yaw_rad = (math.radians(yaw_deg) if yaw_deg is not None
               else math.atan2(-hall_axis[1], -hall_axis[0]))   # -axis = 버튼 향함(forward=+X)
    quat = (math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0))
    return (robot_x, robot_y, 0.0), quat, yaw_rad


def respawn_robot(robot, pos, quat, reset_joints=True):
    """로봇 루트를 주어진 world pos+quat 으로 재배치(+ 옵션으로 관절 home + 속도 0).
    reset_robot_to_initial 의 랜덤판 — 고정 init_state 대신 새 pos/quat 을 명시 기록한다
    (write_root_pose_to_sim 으로 PhysX 루트 yaw 반영). 단일 env(origin=0) 가정.

    ⚠️ reset_joints(관절 텔레포트)는 **robot 측 제어기와 비동기 상태 점프**다 — JTC(arm_controller)는
    마지막 명령을 계속 hold 발행하므로 텔레포트 직후 팔이 옛 자세로 도로 끌려가고, 그 끌림 중의
    모든 move_group 실행이 start-state 검증(0.01rad)에서 ABORTED 된다(→ '팔이 안 움직임' 증상).
    executor(MoveIt→JTC)로 팔을 구동하는 auto 모드는 reset_joints=False + 컨트롤된 home 복귀(REHOME
    위상)를 쓴다. teleop(팔을 매 step 직접 hold/구동)은 기존대로 True. docs/failures 2026-07-14 참조."""
    if robot is None:
        return
    import torch
    root_state = robot.data.default_root_state.clone()
    device = root_state.device
    root_state[:, 0:3] = torch.tensor(pos, device=device, dtype=root_state.dtype)
    root_state[:, 3:7] = torch.tensor(quat, device=device, dtype=root_state.dtype)
    root_state[:, 7:] = 0.0
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])
    if reset_joints:
        default_joint_pos = robot.data.default_joint_pos.clone()
        robot.write_joint_state_to_sim(default_joint_pos,
                                       robot.data.default_joint_vel.clone())
    robot.reset()
    if reset_joints:
        # write_joint_state_to_sim 은 물리 상태만 순간 이동시킨다. implicit actuator target이
        # reset 전의 0/옛 값이면 다음 step부터 미명령 관절(특히 gripper)이 다시 그 값으로
        # 끌려간다. state와 target을 함께 맞춰 reset 자세를 실제 hold한다.
        robot.set_joint_position_target(default_joint_pos)
        robot.write_data_to_sim()


def reset_robot_to_initial(robot):
    """로봇을 **초기 스폰 상태**로 복원 — root pose(spawn 위치+yaw) + 관절 home + 속도 0.
    초기 셋업과 에피소드 리셋(1)에서 동일하게 호출해 매 에피소드 초기 조건을 일치시킨다.
    (spawn 시 Xform orientation 만으로는 PhysX articulation 루트 yaw 가 반영 안 됨 — 루트가
     identity 로 초기화되므로, init_state 로 만든 default_root_state 를 명시 기록해야 yaw 적용.)"""
    if robot is None:
        return
    default_root_state = robot.data.default_root_state.clone()   # cfg.init_state = 초기 spawn
    robot.write_root_pose_to_sim(default_root_state[:, :7])       # pos+quat
    robot.write_root_velocity_to_sim(default_root_state[:, 7:])  # 0
    default_joint_pos = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(default_joint_pos,
                                   robot.data.default_joint_vel.clone())   # 관절 home + 속도 0
    robot.reset()
    # 물리 관절값뿐 아니라 implicit actuator target도 같은 ready 자세로 동기화한다.
    # 이후 ROS2 bridge는 메시지에 포함된 팔 관절만 덮어쓰므로, 미포함 gripper/head/lift는
    # cfg의 default target을 계속 유지한다.
    robot.set_joint_position_target(default_joint_pos)
    robot.write_data_to_sim()


def build_ros2_arm_bridge(stage, graph_prim, robot_prim, command_topic, domain_id):
    """OmniGraph ROS2 팔 브리지 (L3 = robot/drive_frontier_arm_ros2.py 와 동일):
    OnPlaybackTick → ROS2Context → ROS2 Subscribe Joint State(command_topic)
    → IsaacArticulationController(robot_prim). 메시지의 jointNames(팔 관절) 만 구동하므로
    베이스/헤드 등 그 외 관절은 영향 없음(robot-agnostic). rmw_zenoh dlopen 위해 LD_LIBRARY_PATH 필요."""
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.prims import set_targets
    enable_extension("isaacsim.ros2.bridge")   # ROS2* 노드 생성 전에 활성화
    og.Controller.edit(
        {"graph_path": graph_prim, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnPlaybackTick"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("SubscribeJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("Context.inputs:domain_id", domain_id),
                ("SubscribeJointState.inputs:topicName", command_topic),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnTick.outputs:tick", "SubscribeJointState.inputs:execIn"),
                ("OnTick.outputs:tick", "ArticulationController.inputs:execIn"),
                ("Context.outputs:context", "SubscribeJointState.inputs:context"),
                ("SubscribeJointState.outputs:jointNames",
                 "ArticulationController.inputs:jointNames"),
                ("SubscribeJointState.outputs:positionCommand",
                 "ArticulationController.inputs:positionCommand"),
            ],
        },
    )
    set_targets(prim=stage.GetPrimAtPath(f"{graph_prim}/ArticulationController"),
                attribute="inputs:targetPrim", target_prim_paths=[robot_prim])


class RobotSession:
    """세 모드(teleop/auto/inference)가 **보유(합성)** 하는 로봇 공통 기계부(상태+동작).

    코어가 소유한 씬(엘리베이터/landing/cabin)·sim 위에서, 이 세션이 로봇 스폰·자기충돌
    필터·카메라·ROS2 팔 브리지·레코더·per-step 캡처·에피소드 리셋을 담당한다. 모드는 이
    세션을 들고 코어 계약(spawn/after_reset/…)을 위임 구현한다(상속 아님 — peer 모드들이 공유).

    robot-agnostic: 로봇 정의는 collector.yaml robot.cfg_module 에서 동적 로드.
    """

    def __init__(self, run, args_cli, stage, sim_dt):
        self.run = run
        self.args = args_cli
        self.stage = stage
        self.sim_dt = sim_dt
        self.robot = None
        self.leader_enabled = False
        self.mobile_enabled = False
        self.live_mobile_command = None
        self.camera_factory = None    # cfg_module 에서 로드한 (prim_path)->{name:CameraCfg} (spawn 에서 채움)
        self.cameras = {}             # config robot.cameras 로 선택된 Camera 센서 (name → Camera)
        self.recorder = None
        self.record_active = False
        # 스폰 위치 랜덤화용 전용 RNG(씬 조립 RNG 와 분리 → 재현성). hall_geo 는 spawn 에서 보관.
        self._spawn_rng = random.Random(run.seed)
        self._hall_geo = None
        self.last_spawn = None        # 최신 실제 요청 배치/월드 pose(로그·HDF5 metadata)
        self.record_joint_idx = []    # run.robot.joints → articulation DOF 인덱스 (수집 대상)
        self.record_every = 1         # 60Hz → record.hz 다운샘플 step 간격
        self.record_fps = 1.0 / sim_dt
        # 코어가 bind_scene 으로 주입 (save/restart 시 씬 리셋·캡처 메타에 사용)
        self.ev = self.elevator = self.floors = None
        self.start_floor = self.target_floor = None

    # ── 배치 산출: CLI override(--robot-*) 우선(고정), 없으면 SpawnAxis.sample(rng) ──
    def sample_placement(self):
        """현재 에피소드용 (standoff, lateral, yaw_deg) 산출. CLI override 있으면 그 고정값
        (랜덤 안 함), 없으면 config robot.spawn 의 축에서 샘플(스칼라면 고정, 범위면 랜덤)."""
        spawn, args, rng = self.run.robot.spawn, self.args, self._spawn_rng
        standoff = (args.robot_standoff if args.robot_standoff is not None
                    else spawn.standoff.sample(rng))
        lateral = (args.robot_lateral if args.robot_lateral is not None
                   else spawn.lateral.sample(rng))
        if args.robot_yaw is not None:
            yaw_deg = args.robot_yaw
        else:
            yaw_deg = spawn.yaw.sample(rng) if spawn.yaw is not None else None
        return standoff, lateral, yaw_deg

    # ── 스폰 (sim.reset 전) ── hall 버튼 앞에 로봇 + 자기충돌 필터 + 카메라 + ROS2 팔 브리지 ──
    def spawn_robot(self, hall_geo, start_floor, placement=None):
        run, args_cli = self.run, self.args
        self._hall_geo = hall_geo   # 리셋 재스폰에서 재사용(static facade 라 reset 전 USD 로 확정)
        # auto left-observation calibration은 검증된 기준 placement를 명시한다. 그 외 모드는
        # 첫 에피소드부터 config 범위를 샘플해 init_state에 굽는다.
        standoff, lateral, yaw_deg = (
            tuple(placement) if placement is not None else self.sample_placement()
        )
        pos, quat, yaw_rad = compute_spawn_pose(hall_geo, standoff, lateral, yaw_deg)
        self._remember_spawn(standoff, lateral, yaw_rad, pos, quat)
        # 로봇 정의 = collector.yaml robot.cfg_module 에서 동적 로드(robot-agnostic). cfg_symbol
        # (ArticulationCfg)을 복제해 usd/pos/yaw 만 덮어쓴다 — 나머지(actuator·관절 home)는 로봇 cfg 소유.
        base_cfg, self.camera_factory, self_collision_filter_groups = load_robot_cfg(
            run.robot.cfg_module, run.robot.cfg_symbol, run.robot.camera_factory)
        self.robot_module = getattr(self.camera_factory, "_collector_robot_module", None)
        validate_contract = getattr(self.robot_module, "validate_collection_contract", None)
        if validate_contract is not None:
            validate_contract(run)
        robot_cfg = copy.deepcopy(base_cfg).replace(prim_path=ROBOT_PRIM)
        robot_cfg.spawn.usd_path = run.robot.usd
        robot_cfg.init_state.pos = pos
        robot_cfg.init_state.rot = quat
        if self.mobile_enabled:
            configure_mobile = getattr(self.robot_module, 'configure_mobile_cfg', None)
            if configure_mobile is None:
                raise ValueError('This robot cfg does not support leader mobile teleop')
            configure_mobile(robot_cfg)
        self.robot = RobotArticulation(robot_cfg)
        if self.mobile_enabled:
            self.robot_module.configure_mobile_scene(self.stage, ROBOT_PRIM)
        print(f"=== robot spawn @ hall {start_floor} 앞 ({pos[0]:.2f}, {pos[1]:.2f}) "
              f"standoff={standoff:.2f} lateral={lateral:+.2f} yaw={math.degrees(yaw_rad):.0f}° ===")

        # 자기충돌 필터 — RobotArticulation 이 prim 을 stage 에 올린 직후(=sim.reset 전)에 적용해야
        # PhysX 가 articulation 파싱 시 반영. enabled_self_collisions=True 로 팔↔torso/body 는
        # 충돌하되 드라이브트레인 내부(섀시·조향·바퀴) 비-인접 쌍 충돌이 베이스를 떨게 하는 걸 제거.
        apply_self_collision_filters(self.stage, ROBOT_PRIM, self_collision_filter_groups)

        # 카메라: config robot.cameras 로 선택된 것만 생성 (cfg_module 의 camera_factory 가 정의, 여기선 선택).
        if run.robot.cameras:
            if self.camera_factory is None:
                raise SystemExit(f"robot.cameras 선택했으나 cfg_module 에 camera_factory "
                                 f"'{run.robot.camera_factory}' 미지정/미발견")
            all_cam_cfgs = self.camera_factory(ROBOT_PRIM)
            unknown = [name for name in run.robot.cameras if name not in all_cam_cfgs]
            if unknown:
                raise SystemExit(f"robot.cameras 에 정의되지 않은 카메라: {unknown} "
                                 f"(가능: {sorted(all_cam_cfgs)})")
            self.cameras = {name: Camera(cfg=all_cam_cfgs[name]) for name in run.robot.cameras}
            print(f"=== 카메라 {len(self.cameras)}대 생성: {list(self.cameras)} (뷰포트 카메라 메뉴에서 선택) ===")

        configure = getattr(self.robot_module, "configure_scene", None)
        if configure is not None:
            configure(self.stage, ROBOT_PRIM)

        # 팔 관절 = L3 ROS2 브리지로 leader teleop 구동 (메시지 jointNames 만; --no-arm-bridge 로 비활성).
        if not args_cli.no_arm_bridge and not self.leader_enabled:
            build_ros2_arm_bridge(self.stage, ARM_BRIDGE_GRAPH, ROBOT_PRIM,
                                  args_cli.command_topic, args_cli.domain_id)
            print(f"=== ROS2 팔 브리지: {args_cli.command_topic} (JointState) "
                  f"DOMAIN={args_cli.domain_id} → {ROBOT_PRIM} 팔 구동 ===")

    # ── 코어 씬 refs 주입 (save/restart 시 씬 리셋·캡처 메타에 사용) ──
    def bind_scene(self, ev, elevator, floors, start_floor, target_floor):
        self.ev, self.elevator, self.floors = ev, elevator, floors
        self.appearance = getattr(ev, 'appearance_randomizer', None)
        self.start_floor, self.target_floor = start_floor, target_floor

    def prepare_appearance(self):
        if self.appearance is not None:
            self.appearance.prepare_next()

    def appearance_ready(self):
        appearance = getattr(self, 'appearance', None)
        return appearance is None or appearance.ready(self.cameras)

    def appearance_metadata(self):
        return None if self.appearance is None else self.appearance.recording_snapshot(self.cameras)

    # ── sim.reset 후: 로봇 초기화 + joints 검증(fail-fast) ── (레코더 셋업은 setup_recorder 로 분리) ──
    def init_robot_validate_joints(self):
        run = self.run
        reset_robot_to_initial(self.robot)   # 초기 spawn pose(+yaw) + 관절 home 명시 적용
        # config robot.joints 가 실제 articulation DOF 에 있는지 검증(fail-fast). 수집(T5)은 이 목록 사용.
        self.record_joint_idx = []
        if run.robot.joints:
            unknown_joints = [name for name in run.robot.joints if name not in self.robot.joint_names]
            if unknown_joints:
                raise SystemExit(f"robot.joints 에 없는 조인트: {unknown_joints} "
                                 f"(로봇 DOF: {list(self.robot.joint_names)})")
            self.record_joint_idx = [list(self.robot.joint_names).index(name)
                                     for name in run.robot.joints]
            print(f"=== 수집 대상 joints {len(run.robot.joints)}개: {run.robot.joints} ===")

    # ── 레코더 셋업 (teleop/auto 만 호출; inference 는 기록 없음) ──
    #    ⚠️ recorder 객체만 만들고 begin() 은 하지 않는다(K1: 녹화 자동 시작 폐지).
    #    녹화 시작 = teleop 키1(rec_start) / auto 는 양팔 home 정착 뒤 begin.
    def setup_recorder(self):
        run = self.run
        # 데이터 수집(T5): output_dir(저장 경로) + (카메라 또는 joints) 면 활성.
        # 단일 스위치 = output_dir(없으면 비활성) — 별도 record.enabled 플래그 제거됨.
        self.record_active = (
            run.output_dir is not None
            and bool(self.cameras or run.robot.joints or run.robot.mobile)
        )
        sim_hz = 1.0 / self.sim_dt
        if run.record.hz > sim_hz:
            raise SystemExit(
                f"common.record.hz({run.record.hz})는 simulation Hz({sim_hz:g}) 이하여야 합니다"
            )
        self.record_every = max(1, round(sim_hz / run.record.hz))
        self.record_fps = sim_hz / self.record_every
        if not math.isclose(self.record_fps, run.record.hz, rel_tol=1e-9, abs_tol=1e-9):
            raise SystemExit(
                f"common.record.hz={run.record.hz:g}는 {sim_hz:g}Hz simulation step으로 정확히 "
                f"구현할 수 없습니다(가까운 실제값={self.record_fps:g}Hz). "
                "simulation Hz의 정수 약수를 사용하세요."
            )
        if self.record_active:
            run_tag = (f"{Path(run.building_path).stem}_seed{run.seed}_"
                       f"{datetime.now().strftime('%Y%m%d-%H%M%S')}")   # D5: building+seed+timestamp
            self.recorder = EpisodeRecorder(run.output_dir, run_tag, run.robot.joints,
                                            list(self.cameras), run.record.depth, self.record_fps,
                                            robot_type=run.robot.robot_type,
                                            task_desc=run.task_desc,
                                            calibration_metadata=getattr(getattr(self, "robot_module", None), "CALIBRATION_METADATA", {}),
                                            mobile_names=(
                                                run.robot.mobile.names
                                                if run.robot.mobile is not None
                                                else ()
                                            ))
            print(f"=== 수집 준비 → {self.recorder.run_dir} | {self.record_fps:g}Hz"
                  f"(every {self.record_every} step) "
                  f"depth={run.record.depth} "
                  "(teleop=키1, auto=양팔 home에서 녹화 시작) ===")

    # ── record_hz 다운샘플 캡처 1프레임 적재(기록 중일 때만). teleop/auto 공용 ──
    def capture_frame(self, step):
        # Camera/SensorBase.update(dt)는 호출된 dt만큼만 내부 timestamp를 전진시킨다.
        # 따라서 저장 tick에서만 sim_dt(1/60s)를 주면 카메라의 실제 내부 갱신률이 요청값보다
        # 낮아진다. 센서 시간은 매 simulation step 전진시키고,
        # HDF5 append만 아래 record_every gate에서 다운샘플한다.
        recording = (
            self.record_active
            and self.recorder is not None
            and self.recorder.recording
        )
        due = advance_cameras_and_check_due(
            self.cameras.values(), self.sim_dt,
            recording=recording, step=step, record_every=self.record_every,
        )
        if self.appearance is not None:
            self.appearance.observe(self.cameras, self.sim_dt)
        if not due:
            return
        run = self.run
        images = {name: camera.data.output["rgb"][0].cpu().numpy()[..., :3]
                  for name, camera in self.cameras.items()}
        depths = None
        if run.record.depth:
            depths = {}
            for name, camera in self.cameras.items():
                depth = camera.data.output["distance_to_image_plane"][0].cpu().numpy()
                # Isaac Lab Camera depth 출력은 보통 (H,W,1). HDF5 계약은 (H,W).
                if depth.ndim == 3 and depth.shape[-1] == 1:
                    depth = depth[..., 0]
                depths[name] = depth
        joint_pos = self.robot.data.joint_pos[0, self.record_joint_idx].cpu().numpy()
        joint_vel = self.robot.data.joint_vel[0, self.record_joint_idx].cpu().numpy()
        try:
            targets = self.robot.root_physx_view.get_dof_position_targets()
            joint_target = targets[0, self.record_joint_idx].cpu().numpy()
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(
                "PhysX joint position target을 읽지 못했습니다. achieved position으로 "
                "대체하면 action 의미가 손상되므로 프레임 저장을 중단합니다."
            ) from error
        mobile_velocity = None
        mobile_command = None
        if run.robot.mobile is not None:
            root_linear_velocity = self.robot.data.root_lin_vel_b[0]
            root_angular_velocity = self.robot.data.root_ang_vel_b[0]
            mobile_velocity = (
                float(root_linear_velocity[0].item()),
                float(root_linear_velocity[1].item()),
                float(root_angular_velocity[2].item()),
            )
            # Leader mobile은 runtime이 실제 적용한 제한/조향 대기 결과를 기록한다.
            # 그 외 경로는 YAML에 명시된 owner 값을 사용한다.
            mobile_command = (self.live_mobile_command if self.mobile_enabled
                              else run.robot.mobile.command)
            if mobile_command is None:
                raise RuntimeError('Mobile teleop has no applied command for this frame')
        validate = getattr(getattr(self, "robot_module", None), "validate_recorded_joints", None)
        if validate is not None:
            validate(run.robot.joints, joint_pos, joint_target)
        self.recorder.append(images=images, depths=depths,
                             joint_pos=joint_pos, joint_vel=joint_vel, joint_target=joint_target,
                             mobile_velocity=mobile_velocity,
                             mobile_command=mobile_command,
                             fsm_state=self.elevator.state.value,
                             dest_floor=self.elevator._dest_floor, sim_step=step)

    # ── 다음 에피소드용 로봇 재스폰(재샘플) + 씬(버튼/도어/cabin/FSM) 초기화 ──
    #    레코더 discard/begin 은 호출하지 않는다 — 호출자(모드)가 정책에 맞게 처리. (standoff,lateral,yaw_rad) 반환.
    def reset_episode_scene(self, reset_arm_joints=True):
        standoff, lateral, yaw_deg = self.sample_placement()
        pos, quat, yaw_rad = compute_spawn_pose(self._hall_geo, standoff, lateral, yaw_deg)
        self._remember_spawn(standoff, lateral, yaw_rad, pos, quat)
        respawn_robot(self.robot, pos, quat, reset_joints=reset_arm_joints)  # 새 spawn 위치(+yaw)(+관절 home)
        # 버튼/도어/cabin/FSM/indicator를 target_floor 하나로 원자 reset한다.
        self.elevator.reset(self.target_floor)
        self.prepare_appearance()
        return standoff, lateral, yaw_rad

    def _remember_spawn(self, standoff, lateral, yaw_rad, position, quaternion):
        """요청한 최신 root 배치를 진단·episode metadata용 plain 값으로 보관한다."""
        self.last_spawn = {
            "standoff": float(standoff),
            "lateral": float(lateral),
            "yaw_rad": float(yaw_rad),
            "position": tuple(float(value) for value in position),
            "quaternion_wxyz": tuple(float(value) for value in quaternion),
        }
