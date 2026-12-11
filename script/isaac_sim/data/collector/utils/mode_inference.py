"""mode_inference.py — collector inference(VLA 정책 추론) 모드 모듈.

teleop/auto 와 같은 공통 코어(run_multifloor_interactive: 엘리베이터 씬 조립·InteractiveElevator
FSM·landing·film cam) 위에서 돌되, 데이터 수집(HDF5) 대신 **VLA 정책 추론**을 위한 관측을
ROS2 로 발행한다. 팔은 teleop 과 동일한 액션 브리지(`/isaac/joint_command` 구독)로 구동되며,
추론에선 그 소스가 leader가 아니라 Cyclo 정책(ACT/LeRobot→relay)이다.

  공통 코어(씬+FSM) + 로봇 스폰·액션 브리지(mode_teleop 재사용)
    + [신규] 관측 발행: ROS2PublishJointState(/isaac/joint_states 전체 DOF)
                      + ROS2CameraHelper×N(/isaac/<name>/image_raw)
  별도 어댑터(ROS2 system py3.12): joint_state_splitter → /joint_states(19),
                                   image_republisher → 3 camera compressed topics,
                                   relay → /isaac/joint_command (4 action 그룹 병합)

정책이 hall 버튼을 누르면 InteractiveElevator FSM 이 반응(소환·도어·운행) — 학습(evButtonPush)과
동일한 환경. 수집(mode_teleop/mode_auto)과 달리 기록(HDF5)은 하지 않는다.

관측 토픽 계약은 robot_interface.yaml(로봇 폴더, cfg_module 과 동거)에서 읽는다 — run_observation_scene
및 splitter/republisher 와 **동일 계약**. 추론 그래프 빌더는 inference/isaac_ros2_graph 재사용(로봇 비의존).

⚠️ 물리 device=cpu(코어가 이미 설정 — joint publish GPU 버그 회피). AppLauncher 기동 후 import.
"""
import sys
from pathlib import Path

from mode_utils import (RobotSession, ROBOT_PRIM, ARM_BRIDGE_GRAPH,
                        reset_robot_to_initial, hold_robot)
from config_loader import load_robot_interface

# 추론 공유 OmniGraph 빌더(관측 발행) — inference/ 디렉토리(수집과 분리, 로봇 비의존).
_INFERENCE_DIR = Path(__file__).resolve().parents[3] / "inference"
if str(_INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(_INFERENCE_DIR))
import isaac_ros2_graph as ros2_graph                       # noqa: E402

JOINT_PUBLISH_GRAPH = "/World/ROS2JointStateBridge"
CAMERA_PUBLISH_GRAPH = "/World/ROS2CameraBridge"
ODOMETRY_GRAPH = "/World/ROS2FixedOdometry"


class InferenceMode:
    """inference 모드 — RobotSession(로봇 스폰 + 액션 브리지) 보유(합성) + 관측 발행(joint/camera), 기록 없음.

    수명주기는 코어가 teleop/auto 와 동일하게 호출(spawn→bind_scene→after_reset→...→handle_step).
    teleop 대비 차이: (1) 카메라/joint 관측을 ROS2 로 발행, (2) HDF5 기록 비활성,
    (3) per-step 은 정책+FSM(코어)이 구동하므로 위임 작업 없음(handle_step=no-op).
    (상속→합성 리팩터 — TeleopRobotMode 상속 제거, RobotSession 합성. 구조 = utils/MODES.md.)
    """

    def __init__(self, run, args_cli, stage, sim_dt):
        self.run = run
        self.args = args_cli
        self.stage = stage
        self.session = RobotSession(run, args_cli, stage, sim_dt)
        if run.robot is None:
            raise SystemExit("mode=inference 인데 common.robot 블록(usd) 없음 — 로봇 스폰 불가.")
        # robot_interface.yaml = 로봇의 ROS2 I/O 계약(관측 토픽·domain). cfg_module 과 동거(같은 폴더).
        interface_path = getattr(args_cli, "interface", "") or \
            str(Path(run.robot.cfg_module).parent / "robot_interface.yaml")
        self.interface = load_robot_interface(interface_path)
        self._interface_path = interface_path
        if self.interface.domain_id != self.args.domain_id:
            raise ValueError("--domain-id and interface transport.domain_id must match")
        if self.interface.command_topic != self.args.command_topic:
            raise ValueError("--command-topic and interface action.command_topic must match")
        self._odom_reference = None
        self._camera_specs = []   # spawn 에서 채움: [(name, render_product_path, raw_topic), ...]
        self._frozen = False      # 키 3 토글: True 면 팔 브리지 정지 + home 고정(정책 명령 무시)

    # ── 코어 계약(session 위임) — 상속 base 제거로 명시 구현 ──
    def bind_scene(self, ev, elevator, floors, start_floor, target_floor):
        self.session.bind_scene(ev, elevator, floors, start_floor, target_floor)

    def warmup_hold(self):
        hold_robot(self.session.robot)

    def update(self):
        self.session.robot.update(self.session.sim_dt)
        self._update_odometry()

    @property
    def record_active(self):
        return self.session.record_active   # inference 는 항상 False(레코더 셋업 안 함)

    # ── spawn: teleop 토대(로봇+카메라+액션 브리지) + 카메라 관측 발행 그래프(reset 전) ──
    def spawn(self, hall_geo, start_floor):
        self.session.spawn_robot(hall_geo, start_floor)   # 로봇 + 카메라 센서 + 액션 브리지 + 자기충돌 필터
        import omni.replicator.core as rep
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.ros2.bridge")   # 관측 그래프 노드 생성 전 활성화(super 에서 이미 켰을 수 있음)

        # robot_interface 가 고른 카메라만 render product + CameraHelper(/isaac/<name>/image_raw) 로 발행.
        # 카메라 prim/해상도는 cfg_module 의 camera_factory 정의에서(session.spawn_robot 이 같은 prim 을 스폰).
        if self.interface.cameras:
            if self.session.camera_factory is None:
                raise SystemExit("robot_interface 에 카메라가 있으나 cfg_module 에 camera_factory 없음")
            all_cam_cfgs = self.session.camera_factory(ROBOT_PRIM)
            for camera in self.interface.cameras:
                if camera.name not in all_cam_cfgs:
                    raise SystemExit(f"robot_interface camera '{camera.name}' 가 camera_factory 정의에 없음 "
                                     f"(가능: {sorted(all_cam_cfgs)})")
                camera_cfg = all_cam_cfgs[camera.name]
                render_product = rep.create.render_product(
                    camera_cfg.prim_path, (camera_cfg.width, camera_cfg.height))
                self._camera_specs.append(
                    (camera.name, render_product.path, ros2_graph.isaac_raw_topic(camera.name)))
            ros2_graph.build_camera_publish_graph(
                CAMERA_PUBLISH_GRAPH, self._camera_specs, self.args.domain_id)
            print(f"=== inference: 카메라 관측 발행 {len(self._camera_specs)}대 → "
                  f"{[spec[2] for spec in self._camera_specs]} ===")

    # ── after_reset: 로봇 초기화 + joints 검증(fail-fast) + joint 관측 발행(reset 후) — 기록 없음 ──
    def after_reset(self):
        # 레코더 셋업은 건너뛴다(추론은 기록 안 함 → session.record_active 는 False 유지).
        # 로봇 init + joints 검증(fail-fast)만 공용 세션으로 재현.
        self.session.init_robot_validate_joints()

        # joint 관측 발행: articulation 전체 DOF → joint_states_source(/isaac/joint_states).
        # reset 후 호출(physx 뷰 존재해야 ROS2PublishJointState 바인딩). 그룹 분배는 splitter 담당.
        if self.interface.joint_states_source:
            articulation_root = ros2_graph.find_articulation_root(self.stage, ROBOT_PRIM)
            ros2_graph.build_jointstate_publish_graph(
                JOINT_PUBLISH_GRAPH, self.stage, articulation_root,
                self.interface.joint_states_source, self.args.domain_id)
            print(f"=== inference: joint 관측 발행 {self.interface.joint_states_source} (전체 DOF) "
                  f"→ splitter → 그룹 토픽 ===")

        if self.interface.odometry is not None:
            if not self.session.robot.is_fixed_base:
                raise RuntimeError("fixed_base odometry requires a physically fixed articulation")
            self._odom_reference = self.session.robot.data.root_state_w[0, :7].tolist()
            ros2_graph.build_fixed_odometry_graph(ODOMETRY_GRAPH, self.interface.odometry, self.args.domain_id)
            self._update_odometry()

        print(f"=== inference 모드 준비 완료 (기록 없음). 어댑터(별도 py3.12): "
              f"joint_state_splitter · image_republisher · relay 필요 ===")

    def _update_odometry(self):
        if self._odom_reference is None:
            return
        from fixed_base_guard import validate_fixed_root
        try:
            pose = validate_fixed_root(self.session.robot.data.root_state_w[0].tolist(), self._odom_reference)
            ros2_graph.update_fixed_odometry_pose(ODOMETRY_GRAPH, pose)
        except Exception:
            import omni.graph.core as og
            og.get_graph_by_path(ODOMETRY_GRAPH).set_disabled(True)
            self._set_arm_bridge_disabled(True)
            hold_robot(self.session.robot)
            raise

    def play_timeline(self):
        # 액션 브리지 + 관측 발행 그래프의 OnPlaybackTick 이 fire 하도록 timeline play.
        import omni.timeline
        omni.timeline.get_timeline_interface().play()

    def pre_step(self):
        # 평상시엔 팔을 정책(/isaac/joint_command→relay)이 구동 — 코어에서 hold 안 함.
        # FROZEN(키 3) 동안엔 브리지를 끈 상태라 매 step home 타겟으로 고정해 초기 자세 유지.
        if self._frozen:
            hold_robot(self.session.robot)

    def _set_arm_bridge_disabled(self, disabled):
        """ROS2 팔 브리지 OmniGraph(/isaac/joint_command 구독 → ArticulationController) 평가 on/off.
        끄면 latch 된 정책 명령이 더 이상 관절 타겟에 적용되지 않아 home 으로 고정 가능."""
        if self.args.no_arm_bridge:
            return
        import omni.graph.core as og
        graph = og.get_graph_by_path(ARM_BRIDGE_GRAPH)
        if graph is not None:
            graph.set_disabled(disabled)

    def hud_line(self, step, cabin_z):
        elevator = self.session.elevator
        print(f"[inference] {elevator.state.value:13s} {step:6d}  z={cabin_z:7.2f}  "
              f"(arm←정책 /isaac/joint_command)  dest={elevator._dest_floor or '-'}")

    # 추론은 기록이 없어도 키보드는 켠다 — 키5 로 home pose hold 를 토글한다.
    @property
    def keyboard_triggers(self):
        return True

    def keyboard_help(self):
        return ["  5     : home pose hold 토글 — 초기 자세 복원 + 팔 브리지 정지 (다시 5 → 정책 재개)"]

    def handle_step(self, step, oneshot):
        """팔은 정책(/isaac/joint_command→relay), 엘리베이터는 코어 FSM(elevator.update)이 구동.
        추론은 기록·캡처가 없으므로 per-step 위임은 없고, 키5(home hold 토글)만 처리한다.
        (키 1·2·3·4 는 teleop/auto 전용 의미 — 추론에선 미사용.)

        ⚠️ 팔 브리지(ROS2SubscribeJointState)는 마지막 명령을 latch 해 매 tick ArticulationController
        에 먹이므로, 관절 상태만 home 으로 써도 다음 step 에 그 각도로 끌려간다. 따라서 키5 는:
          · 1번째 → 팔 브리지 OmniGraph 정지 + 로봇 초기 자세 + 엘리베이터(캐빈/도어/버튼/FSM) 초기화
                    → pre_step 이 home 고정 유지(FROZEN). 정책 명령이 와도 적용 안 됨.
          · 2번째 → 팔 브리지 재개 → 정책(/isaac/joint_command)이 다시 팔 구동."""
        if oneshot["home_hold"]:
            oneshot["home_hold"] = False
            self._frozen = not self._frozen
            if self._frozen:
                session = self.session
                self._set_arm_bridge_disabled(True)                            # 정책 명령 적용 중단(latch 끌림 차단)
                reset_robot_to_initial(session.robot)                          # root pose(초기 spawn)+관절 home+속도 0
                hold_robot(session.robot)                                      # home 타겟으로 PD 고정(즉시 반영)
                # 버튼/도어/cabin/FSM/indicator를 target_floor 하나로 원자 reset한다.
                session.elevator.reset(session.target_floor)
                print(f"=== 🔄 home hold ON(FROZEN) — 초기 자세 복원 + 팔 브리지 정지 — "
                      f"{session.start_floor}→{session.target_floor} | 다시 5 누르면 정책 재개 ===")
            else:
                self._set_arm_bridge_disabled(False)                        # 팔 브리지 재개
                print("=== ▶ home hold OFF — 팔 브리지 재개, 정책(/isaac/joint_command)이 다시 팔 구동 ===")
