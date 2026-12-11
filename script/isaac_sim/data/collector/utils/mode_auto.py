"""mode_auto.py — collector auto(무인) 모드 모듈 (PLAN_ffw_sg2_cyclo_movel §5).

teleop 과 같은 공통 코어 위에서 돌되, leader teleop 대신:
  press_pose_sampler 로 매 에피소드 버튼 누름 pose 를 뽑아
  approach→press→retreat를 시퀀싱한다. 오른팔은 session/id/phase/base pose/duration,
  head는 session/id/kind/2축/duration을 각각 단일 atomic 배열로 relay에 보내고
  dispatch ACK 뒤에만 수렴 timeout을 시작한다. ee_target TF는 진단 전용이며,
  home은 명시적 양팔 14축 JointTrajectory 요청을 유지한다.
  save/discard → 무인 루프(episodes 회).

합성(composition): 로봇 스폰·카메라·레코더·per-step 캡처는 RobotSession(mode_utils) 보유로 공유. auto 전용 hook 만 구현.

판정 방식(cyclo movel = QP 서보, 도착 신호 없음):
  - approach 도달 = Isaac FK(_ee_reached) — live articulation body pose에 TCP 고정 SE(3)를 합성한
    end_effector world pose가 approach goal 내.
  - press 감지 = 엘리베이터 FSM 전이(_press_detected) — 버튼이 실제로 눌려 소환 시작.
  - home 도달 = Isaac FK pose와 명시적 양팔 14축이 모두 nominal home으로 복귀.
  Isaac 은 /clock + /joint_states 발행(cyclo use_sim_time 정합; docs/failures).

⚠️ AppLauncher 기동 후 import(omni/pxr/isaaclab).
"""
import math
import secrets
from collections import namedtuple
from datetime import datetime, timezone

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul
from pxr import Gf, Usd, UsdGeom

from auto_logic import (
    PRESS_DETECTED,
    PRESS_TIMED_OUT,
    expected_hall_call_detected,
    post_press_pause_complete,
    press_wait_outcome,
)
from left_observation_geometry import (
    button_frame_pose,
    controlled_link_goal_from_button_reference,
    compose_pose,
    inverse_pose,
    pose_error,
    relative_pose,
)
from head_gaze_geometry import optical_angle_deg, project_target, solve_head_gaze
from mode_utils import RobotSession, ROBOT_PRIM, hold_robot
from press_pose_sampler import sample_press_target
import command_envelope as envelope
import ee_target_bridge as eetb

# auto 루프 위상(에피소드 내부 상태기계).
PHASE_HOME_SETTLE = "HOME_INIT"     # 최초 bimanual MoveJ 정착 뒤 Cartesian home pose 캡처
PHASE_LEFT_REFERENCE_ACK = "REF_ACK"  # 왼팔 home→검증 reference MoveL 발행 ack 대기
PHASE_LEFT_REFERENCE_WAIT = "REF_MOVE"  # 왼팔 reference controlled-link pose 수렴 대기
PHASE_CALIBRATE_LEFT = "CALIBRATE"
PHASE_SETTLE = "SETTLE"            # 리셋 직후 물리 정착 + home EE pose 캡처
PHASE_LEFT_ALIGN_ACK = "LEFT_ACK"   # relay unlock+왼팔 MoveL 발행 ack 대기
PHASE_LEFT_ALIGN_WAIT = "LEFT_ALIGN"  # live link7/camera 목표 수렴 대기
PHASE_LEFT_LOCK_WAIT = "LEFT_LOCK"  # measured pose 재잠금 ack 대기
PHASE_LEFT_LOCK_SETTLE = "LEFT_STILL"  # 잠금 뒤 관절 drift/카메라 구도 확인
PHASE_LEFT_FAIL_LOCK_WAIT = "LEFT_SAFE"  # 정렬 실패 후 안전 재잠금 대기
PHASE_EPISODE_HOME_CAPTURE = "HOME_FRAME"  # 양팔 home+button gaze 첫 프레임 녹화·정착
PHASE_HEAD_BUTTON_ACK = "HEAD_BTN_ACK"  # press 전 button gaze relay ack
PHASE_HEAD_BUTTON_WAIT = "HEAD_BTN_MOVE"  # press 전 button gaze joint 수렴
PHASE_HEAD_BUTTON_SETTLE = "HEAD_BTN_VIEW"  # press 전 button framing 정착
PHASE_HEAD_RESULT_ACK = "HEAD_RES_ACK"  # 접수 후 result gaze relay ack
PHASE_HEAD_RESULT_WAIT = "HEAD_RES_MOVE"  # 접수 후 result gaze joint 수렴
PHASE_HEAD_RESULT_SETTLE = "HEAD_RES_VIEW"  # 접수 후 result framing 정착
PHASE_APPROACH_ACK = "APPROACH_ACK"  # atomic approach relay dispatch ack
PHASE_APPROACH_WAIT = "APPROACH"   # approach goal 발행 → EE 수렴(pre-contact) 대기
PHASE_GRIP_CLOSE = "GRIP_CLOSE"
PHASE_GRIP_OPEN = "GRIP_OPEN"
PHASE_PRESS_ACK = "PRESS_ACK"       # atomic press relay dispatch ack
PHASE_PRESS_WAIT = "PRESS"         # press goal 발행 → 버튼 press 감지(엘리베이터 FSM) 대기
PHASE_RETREAT_ACK = "RETREAT_ACK"   # atomic retreat relay dispatch ack
PHASE_POST_PRESS_RETREAT = "RETREAT"  # 성공 press 뒤 기존 approach pose로 후퇴
PHASE_POST_PRESS_PAUSE = "POST_WAIT"  # result framing 뒤 arms-home 시작 전 config 지연
PHASE_HOME_WAIT = "HOME"           # bimanual MoveJ → 양팔 pose+14축 home 수렴 대기
PHASE_LEFT_HOME_LOCK_WAIT = "LHOME_LOCK"  # 왼팔 home pose 재잠금 ack
PHASE_BIMANUAL_HOME_SETTLE = "BOTH_HOME"  # 양팔 pose/joint home 최종 확인
PHASE_REHOME = "REHOME"            # 에피소드 간 **컨트롤된** home 복귀(cyclo 서보) → 완료 후 씬 리셋
PHASE_COOLDOWN = "COOLDOWN"        # save/discard 후 다음 에피소드 전 정착
PHASE_DONE = "DONE"                # episodes 소진 → 무인 루프 종료(idle 유지)

SETTLE_SEC = 0.5                 # 리셋/쿨다운 정착 시간
COOLDOWN_SEC = 0.5
# 총 시도 상한 = episodes × 이 값. 성공 N개를 모을 때까지 돌되, 샘플/도달성 문제로
# 성공률이 0 에 수렴하면 무한루프가 되므로 이 상한에서 경고 후 종료(silent 아님).
_MAX_ATTEMPT_FACTOR = 3
# REHOME 재요청 상한 — home_timeout_sec 내 미도달 시 home 재요청. 초과하면 경고 후 진행
# (그 에피소드는 실패해도 루프는 살림; 무한 REHOME 루프 방지).
_REHOME_MAX_ATTEMPTS = 3

# 앞면 접촉 geometry 결과(world).
PressGeometry = namedtuple(
    "PressGeometry", ["front_center", "normal", "axis_u", "axis_v", "half_u", "half_v"])

# arm_l_link7 PhysX body → cam_left_wrist world-convention optical frame.
# URDF camera_l_joint + camera_l_link_joint와 ffw_sg2_cfg의 right-reference local
# CameraCfg(-0.08m, OpenGL quaternion)를 합성한 값. quaternion은 진단용 world convention이다.
_LEFT_WRIST_CAMERA_OFFSET = (0.105905168, 0.0, 0.007142259)
_LEFT_WRIST_CAMERA_ROTATION_WXYZ = (
    0.475435129,
    0.475435129,
    0.523413258,
    -0.523413258,
)


def _quat_angle_deg(quat_a, quat_b) -> float:
    """두 quaternion(w,x,y,z) 사이 회전각(deg). 부호 무관(|dot|)."""
    dot = abs(sum(quat_a[idx] * quat_b[idx] for idx in range(4)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


class AutoMode:
    """auto(무인) 모드 — RobotSession(공통 기계부) 보유(합성) + press 샘플/ee_target 발행/무인 루프.

    (상속→합성 리팩터 — TeleopRobotMode 상속 제거, RobotSession 합성. 구조 = utils/MODES.md.)
    """

    def __init__(self, run, args_cli, stage, sim_dt):
        self.run = run
        self.args = args_cli
        self.stage = stage
        self.sim_dt = sim_dt
        self.session = RobotSession(run, args_cli, stage, sim_dt)
        if run.auto is None:
            raise SystemExit("mode=auto 인데 collector.yaml 에 'auto' 블록 없음(AutoSpec).")
        if run.robot is None:
            raise SystemExit("mode=auto 인데 common.robot 블록(usd) 없음 — 로봇 스폰 불가.")
        if run.auto.motion is None:
            raise SystemExit("mode=auto 인데 auto.motion(MotionSpec) 없음 — ee_target 연동 불가.")
        self.auto = run.auto
        self.motion = run.auto.motion
        observation = run.auto.left_observation
        self.left_observation = (
            observation if observation is not None and observation.enabled else None
        )
        head_observation = run.auto.head_observation
        self.head_observation = (
            head_observation
            if head_observation is not None and head_observation.enabled
            else None
        )
        self.upper_body_home = run.auto.upper_body_home
        if self.head_observation is not None and self.upper_body_home is None:
            raise SystemExit(
                "auto.head_observation 활성 시 auto.upper_body_home 19축 계약이 필요합니다"
            )
        self._phase = PHASE_SETTLE
        self._phase_start_step = 0
        self._request_id = 0           # 기존 home/left 요청 단조증가 id
        self._transport_session_id = secrets.randbits(32) or 1
        self._relay_instance_id = None
        self._right_request_counter = 0
        self._right_request_id = None
        self._right_command_phase = None
        self._right_command_code = None
        self._right_command_crc = None
        self._right_expected_base_pose = None
        self._episode_count = 0        # 시도한 에피소드 수(K2: 스킵은 미증가 — 예산/성공률 분모)
        self._sample_index = 0         # press 샘플 시드 구동(매 모션 +1). _episode_count 와 분리 →
                                       #   스킵해도 다음 시드가 달라져 같은 막힘 재현을 피함.
        self._current_sample_seed = None    # 현재 모션 진단/HDF5 aux에 사용한 실제 seed
        self._current_sample_index = None   # 현재 모션 진단/HDF5 aux에 사용한 sample index
        self._success_count = 0        # 성공 저장 수
        self._rehome_attempts = 0      # REHOME home 재요청 횟수(에피소드 전이마다 리셋)
        self._planning_frame_prim = None   # goal_frame(base_frame) prim — TF parent
        self._ee_link_prim_path = None     # ee_link_prim USD 존재 검증/로그용
        self._ee_body_index = None         # articulation body tensor의 물리 EE 기준 body index
        self._left_link7_body_index = None # 왼손목 카메라 live FK 기준 PhysX body
        self._head1_body_index = None
        self._head2_body_index = None
        self._head_joint_indices = []
        self._upper_body_home_indices = []
        self._head2_to_camera_pose = None
        self._head_target_kind = None
        self._head_target_path = None
        self._head_target_position = None
        self._head_goal_positions = None
        self._head_request_id = None
        self._head_request_counter = 0
        self._head_command_code = None
        self._head_command_crc = None
        self._head_dispatch_start_step = None
        self._head_background_dispatch = False
        self._head_command_kind = None
        self._head_alignment_context = None
        self._ee_offset_tensor = None      # body local → TCP offset(device/dtype 일치 tensor)
        self._ee_rotation_offset_tensor = None  # body → TCP 고정회전 quaternion tensor
        self._left_camera_offset_tensor = None
        self._left_camera_rotation_tensor = None
        self._left_target_prim = None
        self._button_to_camera_reference = None
        self._reference_camera_distance = None
        self._left_body_goal = None
        self._left_link_goal = None
        self._left_align_request_id = None
        self._left_lock_request_id = None
        self._pending_left_signal = None
        self._left_failure_reason = None
        self._left_lock_after_action = None
        self._left_lock_joint_snapshot = None
        self._left_lock_joint_drift = None
        self._left_locked_camera_metrics = None
        self._left_joint_indices = []
        self._right_joint_indices = []
        self._home_ee_pose = None          # 에피소드 시작 home EE world pose (pos, quat_wxyz) — home goal
        self._right_home_base_pose = None  # 최초 manipulation home의 base-relative right TCP
        self._left_home_body_pose = None   # episode 시작 PhysX body world home
        self._left_home_link_pose = None   # episode 시작 Cyclo controlled-link world home
        self._left_home_body_base_pose = None
        self._left_home_link_base_pose = None
        self._left_home_joint_snapshot = None
        self._right_home_joint_snapshot = None
        self._home_after_action = None
        self._home_requires_upper_body_home = False
        self._pending_episode_success = None
        self._pending_episode_reason = None
        self._approach_goal = None         # (pos, quat_wxyz) approach(pre-contact) 목표 — 발행 후 EE 수렴 판정
        self._press_goal = None            # (pos, quat_wxyz) press 목표 — approach 도달 후 발행
        self._pending_signal = None        # 기존 bimanual home Int32 신호만 다음 step에 level 발행.
        self._failure_reason = None        # 실패 home 복귀 중 확정할 원래 실패 사유
        self._button_role = None
        self._button_key = None
        self._episode_recording_kwargs = None
        self._episode_press_depth_mm = None

    # ── 코어 계약(session 위임) — 상속 base 제거로 명시 구현 ──
    def bind_scene(self, ev, elevator, floors, start_floor, target_floor):
        self.session.bind_scene(ev, elevator, floors, start_floor, target_floor)

    def warmup_hold(self):
        hold_robot(self.session.robot)

    def update(self):
        self.session.robot.update(self.session.sim_dt)

    @property
    def record_active(self):
        return self.session.record_active

    # 무인 루프지만 키보드는 켠다 — 키4 로 막힌 에피소드를 수동 스킵(녹화 비활성이어도 동작).
    @property
    def keyboard_triggers(self):
        return True

    def keyboard_help(self):
        return ["  4     : 스킵 (현재 에피소드 버림 + home 복귀 후 재스폰; 시도수 미증가)"]

    # ── spawn: teleop 토대 + ee_target prim + ee_target_bridge(TF/신호) ──
    def spawn(self, hall_geo, start_floor):
        reference_placement = None
        if self.left_observation is not None:
            reference_placement = (
                self.left_observation.reference_standoff,
                self.left_observation.reference_lateral,
                self.left_observation.reference_yaw_deg,
            )
        self.session.spawn_robot(
            hall_geo, start_floor, placement=reference_placement
        )  # 로봇 + 카메라 + 팔 브리지 + 자기충돌 필터
        # NOTE: /clock + /joint_states 발행(build_sim_state_bridge)은 after_reset 에서 — ROS2PublishJointState
        #   가 physx 텐서 뷰를 만들려면 sim.reset 이후 articulation(GPU) 뷰가 있어야 함(reset 전이면 CPU 뷰로
        #   캐시돼 'Incompatible device' 에러). TF/clock 만이면 무관하나 같은 그래프라 전체를 후행.
        eetb.ensure_ee_target_prim(self.stage, eetb.EE_TARGET_PRIM)
        self._planning_frame_prim = self._find_link_prim(self.motion.goal_frame)
        if self._planning_frame_prim is None:
            raise SystemExit(f"goal_frame(base) prim 못 찾음: '{self.motion.goal_frame}' under {ROBOT_PRIM}")
        # EE 수렴판정 body prim(예 arm_r_link7). fixed-joint 하위 TCP prim은 PhysX body 병합으로
        # live body 목록에 없을 수 있어, 실제 articulation body + 고정 SE(3)로 TCP를 합성한다.
        self._ee_link_prim_path = self._find_link_prim(self.motion.ee_link_prim)
        if self._ee_link_prim_path is None:
            raise SystemExit(f"ee_link_prim 못 찾음: '{self.motion.ee_link_prim}' under {ROBOT_PRIM}")
        eetb.build_ee_target_bridge(
            self.stage, eetb.EE_TARGET_GRAPH, self._planning_frame_prim, eetb.EE_TARGET_PRIM,
            self.motion, self.args.domain_id)
        if self.left_observation is not None:
            if self.left_observation.camera_name not in self.session.cameras:
                raise SystemExit(
                    "auto.left_observation.camera_name이 common.robot.cameras에 없습니다: "
                    f"{self.left_observation.camera_name}"
                )
            self._left_target_prim = f"/World/{self.left_observation.ee_target_frame}"
            eetb.ensure_ee_target_prim(self.stage, self._left_target_prim)
            eetb.build_left_observation_bridge(
                self.stage,
                eetb.LEFT_TARGET_GRAPH,
                self._planning_frame_prim,
                self._left_target_prim,
                self.left_observation,
                self.args.domain_id,
            )
            print(
                "=== auto: left observation TF/signals "
                f"({self.motion.goal_frame}→{self.left_observation.ee_target_frame}) "
                f"camera={self.left_observation.camera_name} "
                f"body={self.left_observation.body_name} ==="
            )
        if self.head_observation is not None:
            if self.head_observation.camera_name not in self.session.cameras:
                raise SystemExit(
                    "auto.head_observation.camera_name이 common.robot.cameras에 없습니다: "
                    f"{self.head_observation.camera_name}"
                )
            eetb.build_head_observation_bridge(
                eetb.HEAD_TARGET_GRAPH,
                self.head_observation,
                self.args.domain_id,
            )
            print(
                "=== auto: head observation atomic command/status "
                f"camera={self.head_observation.camera_name} "
                f"priority={self.head_observation.auto_priority} "
                f"trajectory={self.head_observation.trajectory_topic} ==="
            )
        print(
            "=== auto: right atomic command "
            f"session={self._transport_session_id} "
            f"{self.motion.right_command_topic}->{self.motion.right_status_topic}; "
            f"diagnostic TF({self.motion.goal_frame}→{self.motion.ee_target_frame}) "
            f"| EE 판정 prim={self.motion.ee_link_prim} ==="
        )

    # ── after_reset: teleop 셋업 + auto 루프 상태 초기화 ──
    def after_reset(self):
        self.session.init_robot_validate_joints()        # 로봇 init + joints 검증(fail-fast)
        self._bind_ee_body()                             # PhysX/Fabric 실시간 body pose 판정 경로
        self.session.setup_recorder()                    # 레코더 셋업/begin(record_active 시)
        # sim.reset 이후 = articulation GPU 뷰 존재 → ROS2PublishJointState 가 GPU 텐서 뷰로 생성됨.
        # auto 전용: Isaac→ROS /clock + /joint_states — robot 측 ros2_control(use_sim_time) 활성·구동 필수.
        eetb.build_sim_state_bridge(
            self.stage, eetb.SIM_STATE_GRAPH, ROBOT_PRIM, "/joint_states", self.args.domain_id)
        # Generic publishers run every playback tick.  Before the first real
        # request they must publish the reserved IDLE arrays, never an empty or
        # stale command.
        eetb.clear_right_command(eetb.EE_TARGET_GRAPH)
        if self.head_observation is not None:
            eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
        print("=== auto: Isaac→ROS /clock + /joint_states 발행(robot ros2_control 정합) ===")
        self._button_role = "hall_" + self.auto.hall_direction
        self._button_key = self.session.start_floor
        initial_phase = (
            PHASE_HOME_SETTLE
            if self.left_observation is not None
            else PHASE_SETTLE
        )
        self._enter_phase(initial_phase, step=0)
        if self.left_observation is not None:
            self._home_requires_upper_body_home = True
            self._queue_home_signal()
            self._queue_head_home(step=0)
            print("  [auto] bootstrap bimanual nominal home MoveJ queue")
        print(f"=== auto 루프 시작: episodes={self.auto.episodes} | press={self._button_role}:{self._button_key} ===")

    def play_timeline(self):
        # 팔 브리지·ee_target_bridge 의 OnPlaybackTick 이 fire 하도록 timeline play.
        import omni.timeline
        omni.timeline.get_timeline_interface().play()

    def _command_right_gripper(self, value):
        # Preserve live arm drive targets owned by ROS, changing only the master gripper.
        robot = self.session.robot
        index = robot.joint_names.index("gripper_r_joint1")
        targets = robot.root_physx_view.get_dof_position_targets().clone()
        targets[:, index] = float(value)
        robot.root_physx_view.set_dof_position_targets(targets, robot._ALL_INDICES)
        robot.data.joint_pos_target[:, index] = float(value)
        print(f"  [gripper] command target={value}")

    def _right_gripper_reached(self, value):
        robot = self.session.robot
        index = robot.joint_names.index("gripper_r_joint1")
        return abs(float(robot.data.joint_pos[0, index]) - value) <= 0.05

    def pre_step(self):
        pass   # auto 는 팔을 cyclo movel 서보(→relay→/isaac/joint_command)가 구동 — 코어에서 hold 안 함.

    def hud_line(self, step, cabin_z):
        elapsed = (step - self._phase_start_step) * self.sim_dt
        print(f"[auto ok={self._success_count}/{self.auto.episodes} try={self._episode_count}] "
              f"{self._phase:8s} t={elapsed:4.1f}s  fsm={self.session.elevator.state.name}  z={cabin_z:6.2f}")

    # ── 무인 루프 핵심 ──
    def handle_step(self, step, oneshot):
        """auto 무인 루프 상태기계. 키4(스킵)만 처리, 나머지 키는 무시(무인)."""
        # 키4 → 막힌 에피소드 수동 스킵: 현재 버퍼 폐기 + REHOME(컨트롤된 home) → 재스폰 → SETTLE.
        #   시도수(_episode_count) 미증가(K2) — 수동 스킵은 무료 재시도. 이번 step 은 FSM 진행 생략.
        if oneshot["auto_skip"]:
            oneshot["auto_skip"] = False
            if self._phase == PHASE_DONE:
                print("=== (auto 완료 상태 — 스킵 무시) ===")
                return
            if self._phase in (
                PHASE_HOME_SETTLE,
                PHASE_LEFT_REFERENCE_ACK,
                PHASE_LEFT_REFERENCE_WAIT,
                PHASE_CALIBRATE_LEFT,
            ) or (
                self._phase in (
                    PHASE_HOME_WAIT,
                    PHASE_LEFT_HOME_LOCK_WAIT,
                    PHASE_BIMANUAL_HOME_SETTLE,
                )
                and self._home_after_action == "first_spawn"
            ):
                print("=== (양팔 home/left reference bootstrap 중 — 스킵 무시) ===")
                return
            # 먼저 atomic publisher를 IDLE로 내려 더 이상 command를 반복하지 않는다.
            self._pending_signal = None
            self._clear_atomic_commands()
            if self._phase in (
                PHASE_LEFT_ALIGN_ACK,
                PHASE_LEFT_ALIGN_WAIT,
                PHASE_LEFT_LOCK_WAIT,
                PHASE_LEFT_LOCK_SETTLE,
            ):
                self._begin_left_failure_lock(
                    step, "manual skip", after_action="skip"
                )
                print("=== ⏭ auto 스킵 — 왼팔 안전 재잠금 후 재스폰 ===")
                return
            if self._phase == PHASE_LEFT_FAIL_LOCK_WAIT:
                self._left_lock_after_action = "skip"
                print("=== ⏭ auto 스킵 — 진행 중인 왼팔 안전 재잠금 후 재스폰 ===")
                return
            if self._phase in (
                PHASE_HEAD_BUTTON_ACK,
                PHASE_HEAD_BUTTON_WAIT,
                PHASE_HEAD_BUTTON_SETTLE,
                PHASE_HEAD_RESULT_ACK,
                PHASE_HEAD_RESULT_WAIT,
                PHASE_HEAD_RESULT_SETTLE,
                PHASE_APPROACH_ACK,
                PHASE_APPROACH_WAIT,
                PHASE_GRIP_CLOSE,
                PHASE_GRIP_OPEN,
                PHASE_PRESS_ACK,
                PHASE_PRESS_WAIT,
                PHASE_RETREAT_ACK,
                PHASE_POST_PRESS_RETREAT,
                PHASE_POST_PRESS_PAUSE,
            ):
                self._begin_bimanual_home(
                    step,
                    success=False,
                    reason="manual skip",
                    after_action="skip",
                )
                print("=== ⏭ auto 스킵 — 양팔 nominal MoveJ 후 재스폰 ===")
                return
            if self._phase in (
                PHASE_HOME_WAIT,
                PHASE_LEFT_HOME_LOCK_WAIT,
                PHASE_BIMANUAL_HOME_SETTLE,
            ):
                self._home_after_action = "skip"
                self._pending_episode_success = False
                self._pending_episode_reason = "manual skip"
                print("=== ⏭ auto 스킵 — 진행 중인 양팔 nominal MoveJ 후 재스폰 ===")
                return
            if self._phase in (PHASE_SETTLE, PHASE_EPISODE_HOME_CAPTURE):
                if self.session.record_active and self.session.recorder is not None:
                    self.session.recorder.discard()
                self._after_rehome(step)
                print("=== ⏭ auto 스킵 — 양팔 home에서 즉시 재스폰 ===")
                return
            self._start_next_episode(step)               # discard + home 복귀 후 재스폰/씬 초기화
            print(f"=== ⏭ auto 스킵 — 에피소드 버림 + home 복귀 후 재스폰 (시도수 미증가, try={self._episode_count}) ===")
            return

        self._flush_pending_signal()                     # 기존 home Int32 level 요청
        self._flush_pending_left_signal()
        self.session.capture_frame(step)                 # 에피소드 기록 중이면 캡처(공용 세션)
        if getattr(self, '_appearance_recording_pending', False):
            if self.session.appearance_ready():
                self._begin_episode_recording(step)
            return
        if self._phase == PHASE_SETTLE and not self.session.appearance_ready():
            return
        if self._poll_background_head_dispatch(step):
            return

        elapsed = (step - self._phase_start_step) * self.sim_dt

        if self._phase == PHASE_HOME_SETTLE:
            if elapsed >= SETTLE_SEC:
                joints_valid, joint_diag = self._nominal_joint_home_valid(
                    require_upper_body_home=True
                )
                if joints_valid:
                    self._capture_bimanual_home()
                    self._begin_left_reference_alignment(step)
                elif elapsed > self.auto.home_timeout_sec:
                    self._stop_for_home_failure(
                        step,
                        "bootstrap bimanual MoveJ timeout "
                        f"{self._format_joint_home_diag(joint_diag)}",
                    )

        elif self._phase == PHASE_LEFT_REFERENCE_ACK:
            if eetb.left_align_status() == self._left_align_request_id:
                self._enter_phase(PHASE_LEFT_REFERENCE_WAIT, step)
                print(
                    f"  [auto] left reference#{self._left_align_request_id} "
                    "unlock+MoveL 발행 확인"
                )
            elif elapsed > self.left_observation.align_timeout_sec:
                self._begin_left_failure_lock(
                    step,
                    "left reference relay ack timeout",
                    after_action="stop",
                )

        elif self._phase == PHASE_LEFT_REFERENCE_WAIT:
            if self._left_body_reached():
                eetb.clear_left_align(eetb.LEFT_TARGET_GRAPH)
                self._enter_phase(PHASE_CALIBRATE_LEFT, step)
                print("  [auto] left reference pose 수렴 → calibration 정착")
            elif elapsed > self.left_observation.align_timeout_sec:
                self._log_left_reference_timeout()
                self._begin_left_failure_lock(
                    step,
                    "left reference convergence timeout",
                    after_action="stop",
                )

        elif self._phase == PHASE_CALIBRATE_LEFT:
            if elapsed >= SETTLE_SEC:
                if not self._home_reached():
                    self._begin_left_failure_lock(
                        step,
                        "right arm left home during left reference bootstrap",
                        after_action="stop",
                    )
                    return
                self._calibrate_left_observation(step)

        elif self._phase == PHASE_SETTLE:
            if elapsed >= SETTLE_SEC:
                if self.left_observation is not None:
                    joints_valid, joint_diag = self._nominal_joint_home_valid(
                        require_upper_body_home=False
                    )
                    if not joints_valid:
                        self._stop_for_home_failure(
                            step,
                            "recording 시작 전 nominal joint drift "
                            f"{self._format_joint_home_diag(joint_diag)}",
                        )
                        return
                    self._capture_bimanual_home()
                    home_valid, home_diag = self._bimanual_home_valid(
                        require_upper_body_home=False
                    )
                    if not home_valid:
                        self._stop_for_home_failure(
                            step,
                            "recording 시작 전 home drift "
                            f"{self._format_home_diag(home_diag)}",
                        )
                        return
                else:
                    self._home_ee_pose = self._ee_pose()
                self._prepare_episode_recording(step)

        elif self._phase == PHASE_EPISODE_HOME_CAPTURE:
            if elapsed >= SETTLE_SEC:
                if self.left_observation is not None:
                    home_valid, home_diag = self._bimanual_home_valid(
                        require_upper_body_home=False
                    )
                    if not home_valid:
                        self._stop_for_home_failure(
                            step,
                            "episode start home drift "
                            f"{self._format_home_diag(home_diag)}",
                        )
                        return
                if self.head_observation is not None:
                    head_valid, head_metrics = self._head_camera_valid()
                    if not head_valid or self._head_target_kind != "button":
                        self._log_head_camera_metrics(head_metrics)
                        self._begin_bimanual_home(
                            step,
                            success=False,
                            reason="episode start button gaze changed",
                        )
                        return
                self._continue_after_button_gaze(step)

        elif self._phase in (PHASE_HEAD_BUTTON_ACK, PHASE_HEAD_RESULT_ACK):
            dispatch_state, status = self._head_dispatch_state()
            if dispatch_state == "accepted":
                eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
                next_phase = (
                    PHASE_HEAD_BUTTON_WAIT
                    if self._head_alignment_context == "button"
                    else PHASE_HEAD_RESULT_WAIT
                )
                self._enter_phase(next_phase, step)
                print(
                    f"  [auto] head {self._head_command_kind}"
                    f" s={self._transport_session_id}"
                    f" id={self._head_request_id}"
                    f" crc={self._head_command_crc:08x} "
                    f"trajectory dispatch 확인({status.status})"
                )
            elif dispatch_state in ("rejected", "relay_restart"):
                eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
                reason = (
                    f"atomic relay restarted "
                    f"{self._relay_instance_id}->{status.relay_instance_id}"
                    if dispatch_state == "relay_restart"
                    else f"head dispatch rejected: {status.status}"
                )
                self._begin_bimanual_home(
                    step,
                    success=False,
                    reason=reason,
                )
            elif elapsed > self.head_observation.dispatch_timeout_sec:
                eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
                self._begin_bimanual_home(
                    step,
                    success=False,
                    reason="head dispatch ack timeout",
                )

        elif self._phase in (PHASE_HEAD_BUTTON_WAIT, PHASE_HEAD_RESULT_WAIT):
            if self._head_joint_reached():
                next_phase = (
                    PHASE_HEAD_BUTTON_SETTLE
                    if self._head_alignment_context == "button"
                    else PHASE_HEAD_RESULT_SETTLE
                )
                self._enter_phase(next_phase, step)
                print(
                    f"  [auto] head joints 수렴 → "
                    f"{self.head_observation.settle_sec:.2f}s framing 정착"
                )
            elif elapsed > self.head_observation.align_timeout_sec:
                self._begin_bimanual_home(
                    step,
                    success=False,
                    reason="head joint convergence timeout",
                )

        elif self._phase in (
            PHASE_HEAD_BUTTON_SETTLE,
            PHASE_HEAD_RESULT_SETTLE,
        ):
            if elapsed >= self.head_observation.settle_sec:
                valid, metrics = self._head_camera_valid()
                if not valid:
                    self._log_head_camera_metrics(metrics)
                    self._begin_bimanual_home(
                        step,
                        success=False,
                        reason="head camera framing invalid",
                    )
                else:
                    self._log_head_camera_metrics(metrics)
                    self._complete_head_alignment(step)

        elif self._phase == PHASE_LEFT_ALIGN_ACK:
            if eetb.left_align_status() == self._left_align_request_id:
                self._enter_phase(PHASE_LEFT_ALIGN_WAIT, step)
                print(
                    f"  [auto] left align#{self._left_align_request_id} "
                    "unlock+MoveL 발행 확인"
                )
            elif elapsed > self.left_observation.align_timeout_sec:
                self._begin_left_failure_lock(
                    step, "left align relay ack timeout"
                )

        elif self._phase == PHASE_LEFT_ALIGN_WAIT:
            body_reached = self._left_body_reached()
            camera_valid, _metrics = self._left_camera_valid()
            if body_reached and camera_valid:
                self._request_left_lock(step)
            elif elapsed > self.left_observation.align_timeout_sec:
                self._log_left_alignment_timeout()
                self._begin_left_failure_lock(
                    step, "left observation convergence timeout"
                )

        elif self._phase == PHASE_LEFT_LOCK_WAIT:
            if eetb.left_lock_status() == self._left_lock_request_id:
                eetb.clear_left_lock(eetb.LEFT_TARGET_GRAPH)
                self._left_lock_joint_snapshot = self._left_joint_positions()
                self._enter_phase(PHASE_LEFT_LOCK_SETTLE, step)
                print(
                    f"  [auto] left lock#{self._left_lock_request_id} ack "
                    "→ drift 정착 확인"
                )
            elif elapsed > self.left_observation.lock_timeout_sec:
                self._stop_for_unconfirmed_left_lock(
                    step, "left lock ack timeout"
                )

        elif self._phase == PHASE_LEFT_LOCK_SETTLE:
            if elapsed >= self.left_observation.lock_settle_sec:
                drift = self._left_joint_drift()
                camera_valid, metrics = self._left_camera_valid()
                if drift > self.left_observation.max_joint_drift_rad:
                    self._stop_for_unconfirmed_left_lock(
                        step, f"left joint drift {drift:.6f}rad"
                    )
                elif not camera_valid:
                    self._begin_bimanual_home(
                        step,
                        after_action="finish",
                        success=False,
                        reason="left camera framing changed after lock",
                    )
                else:
                    self._left_lock_joint_drift = drift
                    self._left_locked_camera_metrics = metrics
                    self._store_left_observation_metadata()
                    self._log_left_wrist_target_view(metrics)
                    self._start_right_motion(step)

        elif self._phase == PHASE_LEFT_FAIL_LOCK_WAIT:
            if eetb.left_lock_status() == self._left_lock_request_id:
                eetb.clear_left_lock(eetb.LEFT_TARGET_GRAPH)
                action = self._left_lock_after_action
                reason = self._left_failure_reason or "left observation failure"
                self._left_lock_after_action = None
                self._left_failure_reason = None
                if action == "skip":
                    self._begin_bimanual_home(
                        step, after_action="skip", reason=reason
                    )
                elif action == "stop":
                    self._begin_bimanual_home(
                        step, after_action="stop", reason=reason
                    )
                elif action == "home_stop":
                    self._stop_for_home_failure(step, reason)
                else:
                    self._begin_bimanual_home(
                        step,
                        after_action="finish",
                        success=False,
                        reason=reason,
                    )
            elif elapsed > self.left_observation.lock_timeout_sec:
                self._stop_for_unconfirmed_left_lock(
                    step, "left safety re-lock timeout"
                )

        elif self._phase in (
            PHASE_APPROACH_ACK,
            PHASE_PRESS_ACK,
            PHASE_RETREAT_ACK,
        ):
            dispatch_state, status = self._right_dispatch_state()
            if dispatch_state == "accepted":
                eetb.clear_right_command(eetb.EE_TARGET_GRAPH)
                next_phase = {
                    PHASE_APPROACH_ACK: PHASE_APPROACH_WAIT,
                    PHASE_PRESS_ACK: PHASE_PRESS_WAIT,
                    PHASE_RETREAT_ACK: PHASE_POST_PRESS_RETREAT,
                }[self._phase]
                phase_name = self._right_command_phase
                self._enter_phase(next_phase, step)
                print(
                    f"  [auto] right {phase_name} "
                    f"s={self._transport_session_id} "
                    f"id={self._right_request_id} "
                    f"crc={self._right_command_crc:08x} "
                    f"dispatch 확인({status.status}) "
                    f"base_goal_pos={tuple(round(value, 6) for value in self._right_expected_base_pose[0])}"
                )
            elif dispatch_state in ("rejected", "relay_restart"):
                eetb.clear_right_command(eetb.EE_TARGET_GRAPH)
                reason = (
                    f"atomic relay restarted "
                    f"{self._relay_instance_id}->{status.relay_instance_id}"
                    if dispatch_state == "relay_restart"
                    else f"right dispatch rejected: {status.status}"
                )
                self._begin_bimanual_home(
                    step,
                    success=False,
                    reason=reason,
                )
            elif elapsed > self.motion.dispatch_timeout_sec:
                phase_name = self._right_command_phase
                eetb.clear_right_command(eetb.EE_TARGET_GRAPH)
                self._begin_bimanual_home(
                    step,
                    success=False,
                    reason=f"right {phase_name} dispatch ack timeout",
                )

        elif self._phase == PHASE_APPROACH_WAIT:
            # approach(pre-contact) goal EE 수렴 → press goal 발행. cyclo 도착신호 없어 Isaac FK 판정.
            if self._ee_reached(self._approach_goal, self.motion.reach_pos_tol,
                                self.motion.reach_ori_tol_deg):
                self._command_right_gripper(1.0)
                self._enter_phase(PHASE_GRIP_CLOSE, step)
            elif elapsed > self.auto.approach_timeout_sec:
                self._log_ee_convergence(
                    "approach_timeout", self._approach_goal,
                    self.motion.reach_pos_tol, self.motion.reach_ori_tol_deg,
                )
                self._begin_bimanual_home(
                    step, success=False, reason="approach timeout"
                )

        elif self._phase in (PHASE_GRIP_CLOSE, PHASE_GRIP_OPEN):
            closing = self._phase == PHASE_GRIP_CLOSE
            target = 1.0 if closing else self._right_gripper_home_position()
            if self._right_gripper_reached(target) and elapsed >= 0.3:
                print(f"  [gripper] settled target={target}")
                if closing:
                    self._advance_to_press(step)
                else:
                    self._begin_head_alignment(step, context="result")
            elif elapsed > 2.0:
                self._begin_bimanual_home(step, success=False, reason="gripper settle timeout")

        elif self._phase == PHASE_PRESS_WAIT:
            press_outcome = press_wait_outcome(
                self._press_detected(), elapsed, self.auto.press_timeout_sec
            )
            if press_outcome == PRESS_DETECTED:
                self._begin_post_press_retreat(step)
            elif press_outcome == PRESS_TIMED_OUT:
                self._begin_failed_home(step, elapsed)

        elif self._phase == PHASE_POST_PRESS_RETREAT:
            # The last waypoint is the lowering target; retreat remains precise.
            pos_tol = (self.motion.retreat_lowering_pos_tol
                       if self.motion.retreat_strategy == "lowering" and not self._retreat_waypoints
                       else self.motion.reach_pos_tol)
            if self._ee_reached(self._retreat_goal, pos_tol,
                                self.motion.reach_ori_tol_deg):
                if self._retreat_waypoints:
                    self._dispatch_retreat_waypoint(step)
                else:
                    print(f"  [auto] ep{self._episode_count}: clearance waypoints reached → gripper open")
                    self._command_right_gripper(self._right_gripper_home_position())
                    self._enter_phase(PHASE_GRIP_OPEN, step)
            elif elapsed > self.auto.approach_timeout_sec:
                self._log_ee_convergence("clearance_waypoint_timeout", self._retreat_goal,
                                         pos_tol, self.motion.reach_ori_tol_deg)
                self._clear_atomic_commands()
                if self.session.record_active:
                    self.session.recorder.discard()
                self._enter_phase(PHASE_DONE, step)
                print("=== ⛔ auto 안전 중단: clearance waypoint timeout; direct home forbidden ===")

        elif self._phase == PHASE_POST_PRESS_PAUSE:
            if post_press_pause_complete(
                elapsed, self.auto.post_press_delay_sec
            ):
                self._begin_bimanual_home(
                    step,
                    success=True,
                    reason="button pressed; result gaze persistent",
                    home_head=False,
                )

        elif self._phase == PHASE_HOME_WAIT:
            if self.left_observation is not None:
                home_valid, home_diag = self._bimanual_home_valid(
                    require_upper_body_home=self._home_requires_upper_body_home
                )
            else:
                home_valid = self._home_reached()
                home_diag = None
            if home_valid:
                after_action = self._home_after_action or "finish"
                if self.left_observation is None:
                    if after_action == "skip":
                        if (
                            self.session.record_active
                            and self.session.recorder is not None
                        ):
                            self.session.recorder.discard()
                        self._after_rehome(step)
                    else:
                        self._finish_episode(
                            step,
                            success=bool(self._pending_episode_success),
                            reason=self._pending_episode_reason or "bimanual home reached",
                        )
                else:
                    self._request_left_home_lock(step)
            elif elapsed > self.auto.home_timeout_sec:
                home_diag_text = (
                    self._format_home_diag(home_diag)
                    if home_diag is not None
                    else f"right_pose={self._home_reached()}"
                )
                self._stop_for_home_failure(
                    step,
                    "bimanual MoveJ timeout "
                    f"{home_diag_text}; "
                    f"{self._pending_episode_reason}",
                )

        elif self._phase == PHASE_LEFT_HOME_LOCK_WAIT:
            if eetb.left_lock_status() == self._left_lock_request_id:
                eetb.clear_left_lock(eetb.LEFT_TARGET_GRAPH)
                self._left_lock_joint_snapshot = self._left_joint_positions()
                self._enter_phase(PHASE_BIMANUAL_HOME_SETTLE, step)
                print(
                    f"  [auto] nominal home left lock#{self._left_lock_request_id} ack "
                    "→ 양팔 home 정착 확인"
                )
            elif elapsed > self.left_observation.lock_timeout_sec:
                self._stop_for_unconfirmed_left_lock(
                    step, "nominal home left lock ack timeout"
                )

        elif self._phase == PHASE_BIMANUAL_HOME_SETTLE:
            if elapsed >= self.left_observation.lock_settle_sec:
                home_valid, home_diag = self._bimanual_home_valid(
                    require_upper_body_home=self._home_requires_upper_body_home
                )
                lock_drift = self._left_joint_drift()
                if (
                    not home_valid
                    or lock_drift > self.left_observation.max_joint_drift_rad
                ):
                    self._stop_for_home_failure(
                        step,
                        "bimanual home verification failed "
                        f"{self._format_home_diag(home_diag)} "
                        f"left_lock_drift={lock_drift:.6f}rad",
                    )
                else:
                    if not self._right_gripper_reached(self._right_gripper_home_position()):
                        self._stop_for_home_failure(step, "right gripper not at measured home")
                        return
                    if (
                        bool(self._pending_episode_success)
                        and self.head_observation is not None
                    ):
                        head_valid, head_metrics = self._head_camera_valid()
                        self._log_head_camera_metrics(head_metrics)
                        if not head_valid:
                            self._pending_episode_success = False
                            self._pending_episode_reason = (
                                "head result framing changed during arms home"
                            )
                    self._complete_bimanual_home_action(step, home_diag)

        elif self._phase == PHASE_REHOME:
            # left_observation 비활성 하위호환 경로. non-home 상태로 다음 episode를 강행하지 않는다.
            if self._home_reached():
                self._after_rehome(step)
            elif elapsed > self.auto.home_timeout_sec:
                self._stop_for_home_failure(step, "right REHOME timeout")

        elif self._phase == PHASE_COOLDOWN:
            if elapsed >= COOLDOWN_SEC:
                max_attempts = self.auto.episodes * _MAX_ATTEMPT_FACTOR
                if self._success_count >= self.auto.episodes:
                    self._enter_phase(PHASE_DONE, step)
                    print(f"=== ✅ auto 완료: 성공 {self._success_count}/{self.auto.episodes} "
                          f"({self._episode_count} 시도) ===")
                elif self._episode_count >= max_attempts:
                    self._enter_phase(PHASE_DONE, step)
                    print(f"=== ⚠️ auto 중단: {self._episode_count} 시도 중 성공 {self._success_count} "
                          f"(상한 {max_attempts} 도달, 목표 {self.auto.episodes} 미달 — 샘플/도달성 점검) ===")
                else:
                    self._start_next_episode(step)

        # PHASE_DONE: idle 유지(코어 루프는 계속 — 사용자가 종료).

    # ── atomic right/head command + existing home/left requests ──
    def _queue_goal(self, phase, position, quaternion_wxyz):
        """Publish one session/id/phase/base-pose/duration atomic envelope."""
        duration_by_phase = {
            "approach": self.motion.approach_duration_sec,
            "press": self.motion.press_duration_sec,
            "retreat": self.motion.approach_duration_sec,
        }
        if phase not in duration_by_phase:
            raise ValueError(f"알 수 없는 right atomic phase: {phase}")
        world_goal = (
            tuple(float(value) for value in position),
            tuple(float(value) for value in quaternion_wxyz),
        )
        base_goal = relative_pose(self._base_pose(), world_goal)
        self._right_request_counter += 1
        request_id = self._right_request_counter
        values = envelope.encode_right_command(
            session_id=self._transport_session_id,
            request_id=request_id,
            phase=phase,
            position_base_xyz=base_goal[0],
            quaternion_base_wxyz=base_goal[1],
            duration_sec=duration_by_phase[phase],
        )
        decoded = envelope.decode_right_command(values)
        # TF remains for diagnostics/RViz only and is never read by the relay.
        eetb.set_ee_target_pose(self.stage, position, quaternion_wxyz)
        eetb.set_right_command(values, eetb.EE_TARGET_GRAPH)
        self._right_request_id = request_id
        self._right_command_phase = phase
        self._right_command_code = decoded.phase_code
        self._right_command_crc = decoded.crc32
        self._right_expected_base_pose = base_goal

    def _queue_home_signal(self):
        """Queue exact bimanual joint home without depending on an ee_target TF."""
        eetb.clear_right_command(eetb.EE_TARGET_GRAPH)
        self._pending_signal = "home"

    def _flush_pending_signal(self):
        """Publish the existing exact-home Int32 level request."""
        if self._pending_signal is None:
            return
        phase = self._pending_signal
        self._pending_signal = None
        if phase != "home":
            raise RuntimeError(
                f"legacy pending signal에는 home만 허용됩니다: {phase}"
            )
        self._request_id += 1
        eetb.request_home(eetb.EE_TARGET_GRAPH, self._request_id)

    def _flush_pending_left_signal(self):
        """왼팔 target TF를 한 tick 먼저 안착시킨 뒤 align/lock level 신호를 올린다."""
        if self._pending_left_signal is None:
            return
        signal, request_id = self._pending_left_signal
        self._pending_left_signal = None
        if signal == "align":
            eetb.request_left_align(eetb.LEFT_TARGET_GRAPH, request_id)
        elif signal == "lock":
            eetb.request_left_lock(eetb.LEFT_TARGET_GRAPH, request_id)
        else:
            raise RuntimeError(f"알 수 없는 left observation 신호: {signal}")

    def _queue_head_command(
        self, joint_positions, kind, *, step, background=False
    ):
        """Publish one session/id/kind/two-joint/duration atomic envelope."""
        if self.head_observation is None:
            return
        positions = tuple(float(value) for value in joint_positions)
        if len(positions) != 2:
            raise ValueError(f"head command는 2축이어야: {positions}")
        for index, value in enumerate(positions):
            low, high = self.head_observation.joint_limits[index]
            if not low <= value <= high:
                raise ValueError(
                    f"{self.head_observation.joint_names[index]}={value} "
                    f"limit=[{low},{high}] 밖"
                )
        self._head_request_counter += 1
        self._head_request_id = self._head_request_counter
        values = envelope.encode_head_command(
            session_id=self._transport_session_id,
            request_id=self._head_request_id,
            kind=kind,
            joint_positions=positions,
            duration_sec=self.head_observation.duration_sec,
        )
        decoded = envelope.decode_head_command(values)
        eetb.set_head_command(values, eetb.HEAD_TARGET_GRAPH)
        self._head_goal_positions = positions
        self._head_command_kind = str(kind)
        self._head_command_code = decoded.kind_code
        self._head_command_crc = decoded.crc32
        self._head_dispatch_start_step = int(step)
        self._head_background_dispatch = bool(background)

    def _queue_head_home(self, *, step):
        if self.head_observation is not None:
            self._queue_head_command(
                self.head_observation.home_positions,
                "home",
                step=step,
                background=True,
            )

    def _right_dispatch_state(self):
        return self._dispatch_state(
            eetb.right_command_status(eetb.EE_TARGET_GRAPH),
            request_id=self._right_request_id,
            command_code=self._right_command_code,
            payload_crc=self._right_command_crc,
        )

    def _head_dispatch_state(self):
        return self._dispatch_state(
            eetb.head_command_status(eetb.HEAD_TARGET_GRAPH),
            request_id=self._head_request_id,
            command_code=self._head_command_code,
            payload_crc=self._head_command_crc,
        )

    def _dispatch_state(
        self, raw_status, *, request_id, command_code, payload_crc
    ):
        if (
            request_id is None
            or command_code is None
            or payload_crc is None
            or not raw_status
        ):
            return "pending", None
        try:
            status = envelope.decode_dispatch_status(raw_status)
        except ValueError:
            return "pending", None
        if not envelope.status_matches(
            status,
            session_id=self._transport_session_id,
            request_id=request_id,
            command_code=command_code,
            payload_crc=payload_crc,
        ):
            return "pending", status
        if self._relay_instance_id is None:
            if status.accepted:
                self._relay_instance_id = status.relay_instance_id
                print(
                    "  [auto] atomic relay instance latch="
                    f"{self._relay_instance_id}"
                )
        elif status.relay_instance_id != self._relay_instance_id:
            return "relay_restart", status
        return ("accepted" if status.accepted else "rejected"), status

    def _poll_background_head_dispatch(self, step):
        if (
            self.head_observation is None
            or not self._head_background_dispatch
        ):
            return False
        state, status = self._head_dispatch_state()
        if state == "accepted":
            eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
            self._head_background_dispatch = False
            # Head/home convergence is evaluated only after relay dispatch.
            self._phase_start_step = int(step)
            print(
                f"  [auto] head home s={self._transport_session_id} "
                f"id={self._head_request_id} crc={self._head_command_crc:08x} "
                f"dispatch 확인({status.status})"
            )
            return False
        if state in ("rejected", "relay_restart"):
            eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
            self._head_background_dispatch = False
            reason = (
                f"relay instance changed "
                f"{self._relay_instance_id}->{status.relay_instance_id}"
                if state == "relay_restart"
                else f"head home dispatch rejected: {status.status}"
            )
            self._stop_for_home_failure(
                step, reason
            )
            return True
        elapsed = (
            step - self._head_dispatch_start_step
        ) * self.sim_dt
        if elapsed > self.head_observation.dispatch_timeout_sec:
            eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
            self._head_background_dispatch = False
            self._stop_for_home_failure(
                step, "head home dispatch ack timeout"
            )
            return True
        return True

    def _clear_atomic_commands(self):
        eetb.clear_right_command(eetb.EE_TARGET_GRAPH)
        if self.head_observation is not None:
            eetb.clear_head_command(eetb.HEAD_TARGET_GRAPH)
        self._head_background_dispatch = False

    def _calibrate_left_observation(self, step):
        """검증된 reference spawn에서 button→camera 기준 변환을 live PhysX로 계측한다."""
        geometry = self._press_target_geometry()
        button_pose = button_frame_pose(
            geometry.front_center,
            geometry.normal,
            geometry.axis_u,
            geometry.axis_v,
        )
        camera_pose = self._left_camera_pose()
        self._button_to_camera_reference = relative_pose(button_pose, camera_pose)
        metrics = self._left_camera_metrics()
        if (
            metrics["pixel_u"] is None
            or metrics["pixel_v"] is None
            or not metrics["pixel_inside"]
            or metrics["angle_deg"] > self.left_observation.camera_angle_tol_deg
        ):
            reason = (
                "reference left camera framing invalid: "
                f"distance={metrics['distance']:.4f}m "
                f"angle={metrics['angle_deg']:.3f}deg/"
                f"{self.left_observation.camera_angle_tol_deg:.3f}deg "
                f"pixel={metrics['pixel_text']}"
            )
            self._begin_left_failure_lock(
                step, reason, after_action="stop"
            )
            return
        self._reference_camera_distance = metrics["distance"]
        reference_position, reference_quaternion = self._button_to_camera_reference
        print(
            "  [left_calibration] button→camera reference "
            f"pos={tuple(round(value, 6) for value in reference_position)} "
            f"quat_wxyz={tuple(round(value, 6) for value in reference_quaternion)} "
            f"distance={self._reference_camera_distance:.4f}m "
            f"angle={metrics['angle_deg']:.3f}deg/"
            f"{self.left_observation.camera_angle_tol_deg:.3f}deg "
            f"pixel={metrics['pixel_text']}"
        )
        # 기준 계측 frame은 수집하지 않는다. 양팔을 exact joint home으로 되돌리고 잠근 뒤
        # 첫 실제 random spawn을 적용한다.
        self._begin_bimanual_home(
            step,
            after_action="first_spawn",
            reason="reference calibration complete",
            home_head=True,
        )
        print("  [left_calibration] 완료 → 양팔 nominal home MoveJ")

    def _begin_left_reference_alignment(self, step):
        """양팔 home에서 검증된 base-relative 왼팔 reference pose로 MoveL을 요청한다."""
        base_world_pose = self._base_pose()
        reference_base_pose = (
            tuple(self.left_observation.reference_controlled_link_position),
            tuple(self.left_observation.reference_controlled_link_rotation_wxyz),
        )
        self._left_link_goal = compose_pose(
            base_world_pose, reference_base_pose
        )
        body_to_controlled_link = (
            tuple(self.left_observation.body_to_controlled_link_offset),
            tuple(self.left_observation.body_to_controlled_link_rotation_wxyz),
        )
        self._left_body_goal = compose_pose(
            self._left_link_goal, inverse_pose(body_to_controlled_link)
        )
        goal_position, goal_quaternion = self._left_link_goal
        eetb.set_ee_target_pose(
            self.stage,
            goal_position,
            goal_quaternion,
            prim_path=self._left_target_prim,
        )
        self._request_id += 1
        self._left_align_request_id = self._request_id
        self._pending_left_signal = ("align", self._left_align_request_id)
        self._enter_phase(PHASE_LEFT_REFERENCE_ACK, step)
        print(
            f"  [auto] left reference#{self._left_align_request_id} queue "
            f"base_goal_pos={tuple(round(value, 4) for value in reference_base_pose[0])}"
        )

    def _prepare_left_episode(self):
        """새 base pose에서 왼팔 정렬 요청을 시작하기 전 per-episode 상태를 초기화한다."""
        self._left_body_goal = None
        self._left_link_goal = None
        self._left_align_request_id = None
        self._left_lock_request_id = None
        self._pending_left_signal = None
        self._left_failure_reason = None
        self._left_lock_after_action = None
        self._left_lock_joint_snapshot = None
        self._left_lock_joint_drift = None
        self._left_locked_camera_metrics = None
        eetb.clear_left_align(eetb.LEFT_TARGET_GRAPH)
        eetb.clear_left_lock(eetb.LEFT_TARGET_GRAPH)

    def _begin_left_alignment(self, step):
        """현재 버튼과 reference 구도로 left link7 world goal을 만들고 unlock+MoveL을 요청한다."""
        if self._button_to_camera_reference is None:
            raise RuntimeError("left observation reference calibration이 없습니다")
        geometry = self._press_target_geometry()
        button_pose = button_frame_pose(
            geometry.front_center,
            geometry.normal,
            geometry.axis_u,
            geometry.axis_v,
        )
        body_to_camera = (
            tuple(self.left_observation.camera_offset),
            tuple(self.left_observation.camera_rotation_wxyz),
        )
        body_to_controlled_link = (
            tuple(self.left_observation.body_to_controlled_link_offset),
            tuple(self.left_observation.body_to_controlled_link_rotation_wxyz),
        )
        camera_world_goal = compose_pose(
            button_pose, self._button_to_camera_reference
        )
        self._left_body_goal = compose_pose(
            camera_world_goal, inverse_pose(body_to_camera)
        )
        self._left_link_goal = controlled_link_goal_from_button_reference(
            button_pose,
            self._button_to_camera_reference,
            body_to_camera,
            body_to_controlled_link,
        )
        goal_position, goal_quaternion = self._left_link_goal
        eetb.set_ee_target_pose(
            self.stage,
            goal_position,
            goal_quaternion,
            prim_path=self._left_target_prim,
        )
        self._request_id += 1
        self._left_align_request_id = self._request_id
        self._pending_left_signal = ("align", self._left_align_request_id)
        self._enter_phase(PHASE_LEFT_ALIGN_ACK, step)
        spawn = self.session.last_spawn or {}
        print(
            f"  [auto] left align#{self._left_align_request_id} queue "
            f"spawn(standoff={spawn.get('standoff')}, lateral={spawn.get('lateral')}, "
            f"yaw_rad={spawn.get('yaw_rad')}) "
            f"controlled_goal_pos={tuple(round(value, 4) for value in goal_position)}"
        )

    def _request_left_lock(self, step):
        """정렬 완료 pose에서 Cyclo QP 내부 왼팔 잠금을 요청한다."""
        eetb.clear_left_align(eetb.LEFT_TARGET_GRAPH)
        self._request_id += 1
        self._left_lock_request_id = self._request_id
        self._pending_left_signal = ("lock", self._left_lock_request_id)
        self._enter_phase(PHASE_LEFT_LOCK_WAIT, step)
        print(
            f"  [auto] left observation 수렴 → lock#{self._left_lock_request_id} queue"
        )

    def _right_gripper_home_position(self):
        home = getattr(self, "upper_body_home", None)
        if home is None:
            return 0.0
        return dict(zip(home.joint_names, home.joint_positions))["gripper_r_joint1"]

    def _begin_bimanual_home(
        self,
        step,
        *,
        after_action="finish",
        success=None,
        reason=None,
        home_head=False,
    ):
        """Request exact bimanual MoveJ; only bootstrap may also home the head."""
        self._command_right_gripper(self._right_gripper_home_position())
        self._pending_episode_success = success
        self._pending_episode_reason = reason
        self._home_after_action = after_action
        self._home_requires_upper_body_home = bool(home_head)
        self._clear_atomic_commands()
        self._queue_home_signal()
        if home_head:
            self._queue_head_home(step=step)
        self._enter_phase(PHASE_HOME_WAIT, step)
        head_mode = "head home" if home_head else "head gaze 유지"
        print(
            f"  [auto] ep{self._episode_count}: {reason or 'home requested'} "
            f"→ bimanual nominal home MoveJ ({head_mode}) after={after_action}"
        )

    def _request_left_home_lock(self, step):
        """exact bimanual home 수렴 뒤 왼팔을 QP 내부에서 재잠근다."""
        eetb.clear_left_align(eetb.LEFT_TARGET_GRAPH)
        self._request_id += 1
        self._left_lock_request_id = self._request_id
        self._pending_left_signal = ("lock", self._left_lock_request_id)
        self._enter_phase(PHASE_LEFT_HOME_LOCK_WAIT, step)
        print(
            f"  [auto] bimanual home 수렴 → left lock#{self._left_lock_request_id} queue"
        )

    def _complete_bimanual_home_action(self, step, home_diag):
        """양팔 home 검증 뒤에만 저장·discard·재스폰·중단 후속 동작을 수행한다."""
        action = self._home_after_action
        reason = self._pending_episode_reason or "bimanual home reached"
        success = bool(self._pending_episode_success)
        self._home_after_action = None
        self._home_requires_upper_body_home = False
        self._pending_episode_reason = None
        self._pending_episode_success = None
        print(
            "  [auto] 양팔 home 확인 "
            f"{self._format_home_diag(home_diag)} → {action}"
        )
        if action == "first_spawn":
            self._after_rehome(step)
        elif action == "finish":
            self._finish_episode(
                step,
                success=success,
                reason=f"{reason}; bimanual home reached",
            )
        elif action == "skip":
            if self.session.record_active and self.session.recorder is not None:
                self.session.recorder.discard()
            self._after_rehome(step)
        elif action == "stop":
            if self.session.record_active and self.session.recorder is not None:
                self.session.recorder.discard()
            self._enter_phase(PHASE_DONE, step)
            print(
                "=== ⛔ auto bootstrap 중단: "
                f"{reason}. 양팔 home 복귀 후 종료했습니다. ==="
            )
        else:
            self._stop_for_home_failure(
                step, f"알 수 없는 bimanual home 후속 동작: {action}"
            )

    def _begin_left_failure_lock(self, step, reason, after_action="failure"):
        """정렬 실패/스킵 시 오른팔을 시작하지 않고 현재 왼팔 pose를 안전하게 재잠근다."""
        eetb.clear_left_align(eetb.LEFT_TARGET_GRAPH)
        self._left_failure_reason = reason
        self._left_lock_after_action = after_action
        if self._phase == PHASE_LEFT_LOCK_SETTLE:
            self._begin_bimanual_home(
                step,
                after_action="skip" if after_action == "skip" else "finish",
                success=False,
                reason=reason,
            )
            return
        if self._phase != PHASE_LEFT_LOCK_WAIT:
            self._request_id += 1
            self._left_lock_request_id = self._request_id
            self._pending_left_signal = ("lock", self._left_lock_request_id)
        self._enter_phase(PHASE_LEFT_FAIL_LOCK_WAIT, step)
        print(
            f"  [auto] {reason} → right motion 금지, "
            f"left safety lock#{self._left_lock_request_id}"
        )

    def _stop_for_unconfirmed_left_lock(self, step, reason):
        """왼팔 잠금을 확인할 수 없으면 이후 오른팔 동작/재스폰을 중단한다."""
        self._pending_signal = None
        self._pending_left_signal = None
        self._clear_atomic_commands()
        eetb.clear_left_align(eetb.LEFT_TARGET_GRAPH)
        eetb.clear_left_lock(eetb.LEFT_TARGET_GRAPH)
        if self.session.record_active and self.session.recorder is not None:
            self.session.recorder.discard()
        self._enter_phase(PHASE_DONE, step)
        print(
            "=== ⛔ auto 안전 중단: 왼팔 잠금 미확인 — "
            f"{reason}. controller/relay 로그를 확인하세요. ==="
        )

    def _stop_for_home_failure(self, step, reason):
        """양팔 home을 증명할 수 없으면 저장·재스폰 없이 안전 중단한다."""
        self._pending_signal = None
        self._pending_left_signal = None
        self._clear_atomic_commands()
        if self.left_observation is not None:
            eetb.clear_left_align(eetb.LEFT_TARGET_GRAPH)
            eetb.clear_left_lock(eetb.LEFT_TARGET_GRAPH)
        if self.session.record_active and self.session.recorder is not None:
            self.session.recorder.discard()
        self._enter_phase(PHASE_DONE, step)
        print(
            "=== ⛔ auto 안전 중단: 양팔 home 미확인 — "
            f"{reason}. 저장/다음 스폰을 진행하지 않습니다. ==="
        )

    # ── 위상 전이 ──
    def _enter_phase(self, phase, step):
        self._phase = phase
        self._phase_start_step = step

    def _prepare_episode_recording(self, step):
        """Sample press goal at arms-home, then align head to button before recording."""
        run = self.run
        self._failure_reason = None
        # home pose는 SETTLE의 _capture_bimanual_home()에서 이미 캡처했다.
        geometry = self._press_target_geometry()
        sampling = self.auto.press_sampling
        sample_index = self._sample_index
        sample_seed = run.seed + sample_index
        self._current_sample_seed = sample_seed
        self._current_sample_index = sample_index
        target = sample_press_target(
            geometry.front_center, geometry.normal, geometry.axis_u, geometry.axis_v,
            (geometry.half_u, geometry.half_v),
            approach_cone_deg=sampling.approach_cone_deg, face_margin=sampling.face_margin,
            depth_ratio=sampling.depth_ratio, press_ceiling=sampling.press_ceiling,
            press_threshold=self.session.ev.buttons.press_threshold,         # 버튼 cfg 검출 임계
            seed=sample_seed,                                                # 모션마다 고유(스킵 후에도 재샘플)
            approach_axis_in_ee=tuple(self.motion.approach_axis),
            up_axis_in_ee=tuple(self.motion.up_axis),                        # roll 고정 기준
            roll_offset_deg=self.motion.roll_offset_deg,                    # 접근축 기준 명시적 추가 roll
        )
        self._sample_index += 1                                             # 다음 모션은 새 시드
        # approach(pre-contact) goal = press 위치를 접근방향 반대로 standoff 만큼 후퇴.
        approach_direction = target.approach_direction                      # 버튼 안쪽 향하는 단위(world)
        standoff = self.motion.standoff_dist
        approach_pos = tuple(target.position[axis] - approach_direction[axis] * standoff
                             for axis in range(3))
        self._approach_goal = (approach_pos, target.quaternion_wxyz)
        self._press_goal = (tuple(target.position), target.quaternion_wxyz)

        goal_pose = list(target.position) + list(target.quaternion_wxyz)
        self._episode_recording_kwargs = {
            "start_floor": self.session.start_floor,
            "target_floor": self.session.target_floor,
            "seed": run.seed,
            "goal_pose": goal_pose,
            "button_role": self._button_role,
            "button_key": str(self._button_key),
            "sample_seed": sample_seed,
            "sample_index": sample_index,
            **self._spawn_episode_metadata(include_left_observation=False),
        }
        self._episode_press_depth_mm = target.depth * 1000.0
        print(
            f"  [auto] ep{self._episode_count}: button gaze 준비 "
            f"press={tuple(round(v, 3) for v in target.position)} "
            f"depth={self._episode_press_depth_mm:.2f}mm"
        )
        self._begin_head_alignment(step, context="button")

    def _begin_episode_recording(self, step):
        """Begin only after arms home and physical button gaze are both verified."""
        if not self.session.appearance_ready():
            self._appearance_recording_pending = True
            return
        self._appearance_recording_pending = False
        if self._episode_recording_kwargs is None:
            raise RuntimeError("episode recording metadata가 준비되지 않았습니다")
        if self.session.record_active:
            metadata = dict(self._episode_recording_kwargs)
            metadata['appearance'] = self.session.appearance_metadata()
            self.session.recorder.begin(
                metadata.pop("start_floor"),
                metadata.pop("target_floor"),
                metadata.pop("seed"),
                **metadata,
            )
        self._enter_phase(PHASE_EPISODE_HOME_CAPTURE, step)
        print(
            f"  [auto] ep{self._episode_count}: 녹화 시작 "
            "first frame=양팔 home+head button gaze "
            f"depth={self._episode_press_depth_mm:.2f}mm"
        )

    def _begin_head_alignment(self, step, *, context):
        """Command either the pre-press button gaze or post-trigger result gaze."""
        if context not in ("button", "result"):
            raise ValueError(f"알 수 없는 head alignment context: {context}")
        self._head_alignment_context = context
        if self.head_observation is None:
            if context == "button":
                self._begin_episode_recording(step)
            else:
                self._begin_post_press_pause(step, target_kind="head_disabled")
            return

        if context == "button":
            target_kind = "button"
            target_path = self.session.ev.buttons.body_path_for(
                self._button_role, self._button_key
            )
            if target_path is None:
                self._begin_bimanual_home(
                    step,
                    success=False,
                    reason=(
                        "head button gaze target body 없음: "
                        f"{self._button_role}:{self._button_key}"
                    ),
                )
                return
            target_position = tuple(self._press_target_geometry().front_center)
        else:
            direction = (
                "down"
                if self._button_role == self.session.elevator.ROLE_HALL_DOWN
                else "up"
            )
            selected = self.session.ev.head_observation_target(
                str(self.session.start_floor),
                direction,
                target=self.head_observation.target,
                priority=self.head_observation.auto_priority,
            )
            if selected is None:
                print(
                    "  [auto] post-press result target 없음 "
                    "→ 현재 button gaze 지속"
                )
                self._begin_post_press_pause(step, target_kind="button")
                return
            target_kind, target_path = selected
            target_position = self._world_bound_center(target_path)

        current_joints = self._head_joint_positions()
        solution = solve_head_gaze(
            head1_pose=self._head1_pose(),
            head2_pose=self._head2_pose(),
            current_joint_positions=current_joints,
            head2_to_camera=self._head2_to_camera_pose,
            target_position=target_position,
            joint_limits=self.head_observation.joint_limits,
        )
        if (
            solution.optical_angle_deg
            > self.head_observation.optical_angle_tolerance_deg
        ):
            message = (
                f"head target unreachable kind={target_kind} "
                f"angle={solution.optical_angle_deg:.3f}deg/"
                f"{self.head_observation.optical_angle_tolerance_deg:.3f}deg "
                f"path={target_path}"
            )
            if (
                context == "button"
                or self.head_observation.required_when_present
            ):
                self._begin_bimanual_home(
                    step, success=False, reason=message
                )
                return
            print(f"  [auto] {message} → 현재 button gaze 지속")
            self._begin_post_press_pause(step, target_kind="button")
            return

        self._head_target_kind = target_kind
        self._head_target_path = target_path
        self._head_target_position = target_position
        self._queue_head_command(
            solution.joint_positions,
            f"{context}:{target_kind}",
            step=step,
        )
        next_phase = (
            PHASE_HEAD_BUTTON_ACK
            if context == "button"
            else PHASE_HEAD_RESULT_ACK
        )
        self._enter_phase(next_phase, step)
        print(
            f"  [auto] head {context} gaze#{self._head_request_id} queue "
            f"target={target_kind} path={target_path} joints="
            f"{tuple(round(value, 6) for value in solution.joint_positions)} "
            f"predicted_angle={solution.optical_angle_deg:.3f}deg"
        )

    def _complete_head_alignment(self, step):
        """Dispatch the next action without ever synthesizing a combined ROI."""
        if self._head_alignment_context == "button":
            self._begin_episode_recording(step)
        elif self._head_alignment_context == "result":
            self._begin_post_press_pause(
                step, target_kind=self._head_target_kind
            )
        else:
            raise RuntimeError(
                "head alignment 완료 context가 없습니다"
            )

    def _continue_after_button_gaze(self, step):
        """Start manipulation only after the recorded home+button-view segment."""
        if self.left_observation is not None:
            self._begin_left_alignment(step)
        else:
            self._start_right_motion(step)

    def _begin_post_press_pause(self, step, *, target_kind):
        """Keep result gaze while delaying only the start of arms-home motion."""
        self._enter_phase(PHASE_POST_PRESS_PAUSE, step)
        print(
            f"  [auto] ep{self._episode_count}: result gaze={target_kind} 지속 "
            f"→ arms home 전 {self.auto.post_press_delay_sec:.2f}s delay"
        )

    def _start_right_motion(self, step):
        """왼팔 observation lock 뒤 저장해 둔 오른팔 approach를 시작한다."""
        if self._approach_goal is None or self._press_goal is None:
            raise RuntimeError("episode press 목표가 준비되지 않았습니다")
        approach_pos, approach_quaternion = self._approach_goal
        self._queue_goal("approach", approach_pos, approach_quaternion)
        self._enter_phase(PHASE_APPROACH_ACK, step)
        print(f"  [auto] ep{self._episode_count}: approach={tuple(round(v, 3) for v in approach_pos)} "
              f"press={tuple(round(v, 3) for v in self._press_goal[0])} "
              f"→ approach")

    def _advance_to_press(self, step):
        """approach 도달 → press goal 발행(ee_target=press pose) + press 신호 → PRESS_WAIT."""
        press_pos, press_quat = self._press_goal
        self._queue_goal("press", press_pos, press_quat)
        self._enter_phase(PHASE_PRESS_ACK, step)
        print(f"  [auto] ep{self._episode_count}: approach 도달 → press")

    def _begin_post_press_retreat(self, step):
        """Retract closed fingers, lower away from panel, then allow opening/home."""
        from retreat_path import clearance_waypoints
        if self.motion.retreat_strategy == "home_blend":
            from retreat_path import home_blend_waypoints, UnsafeRetreatGeometry
            try:
                self._retreat_waypoints = home_blend_waypoints(
                    self._press_goal, self._approach_goal, self._home_ee_pose,
                    self.motion.retreat_clearance)
            except UnsafeRetreatGeometry as exc:
                self._retreat_waypoints = []
                self._clear_atomic_commands()
                if self.session.record_active:
                    self.session.recorder.discard()
                self._enter_phase(PHASE_DONE, step)
                print(f"=== ⛔ auto 안전 중단: unsafe retreat geometry: {exc}; direct home forbidden ===")
                return
        elif self.motion.retreat_strategy == "lowering":
            self._retreat_waypoints = clearance_waypoints(
                self._press_goal, self._approach_goal,
                self.motion.retreat_clearance, self.motion.retreat_lowering)
        else:
            raise ValueError("unknown retreat strategy")
        self._dispatch_retreat_waypoint(step)

    def _dispatch_retreat_waypoint(self, step):
        self._retreat_goal = self._retreat_waypoints.pop(0)
        pos, quat = self._retreat_goal
        self._queue_goal("retreat", pos, quat)
        self._enter_phase(PHASE_RETREAT_ACK, step)
        print(f"  [auto] closed-gripper clearance strategy={self.motion.retreat_strategy} waypoint={pos} quaternion={quat} remaining={len(self._retreat_waypoints)}")

    def _begin_failed_home(self, step, elapsed):
        """press 미감지 watchdog → 진단 로그 후 즉시 home을 queue하고 실패 복귀를 기다린다."""
        buttons = self.session.ev.buttons
        displacement = buttons.displacement(self._button_role, self._button_key)
        displacement_text = (
            "unknown" if displacement is None else f"{displacement * 1000.0:.2f}mm"
        )
        threshold_text = f"{buttons.press_threshold * 1000.0:.2f}mm"
        self._failure_reason = "press timeout"
        self._begin_bimanual_home(
            step, success=False, reason="press timeout"
        )
        print(
            f"  [auto] ep{self._episode_count}: press timeout @ {elapsed:.2f}s "
            f"(disp={displacement_text}, threshold={threshold_text}) → immediate home"
        )

    def _finish_episode(self, step, success, reason):
        """에피소드 종료 — save(성공/실패정책) / discard, 카운트 갱신 → COOLDOWN.
        성공 카운트: 기록 활성이면 실제 저장 성공 시, 기록 비활성(output_dir=null 모션 전용 bringup)
        이면 success 자체로 집계 — 안 그러면 성공해도 카운트가 안 올라 max-attempts 까지 헛돎."""
        if self.left_observation is not None:
            home_valid, home_diag = self._bimanual_home_valid(
                require_upper_body_home=False
            )
            if not home_valid:
                self._stop_for_home_failure(
                    step,
                    "finish 직전 home drift "
                    f"{self._format_home_diag(home_diag)}",
                )
                return
        if success and self.head_observation is not None:
            head_valid, head_metrics = self._head_camera_valid()
            self._log_head_camera_metrics(head_metrics)
            if not head_valid:
                success = False
                reason = (
                    "head result framing invalid immediately before save"
                )
        self._episode_count += 1
        self._pending_signal = None                      # 에피소드 종료 — 미발행 신호 폐기
        self._pending_left_signal = None
        self._clear_atomic_commands()
        if self.session.record_active and self.session.recorder.recording:
            if success or self.auto.save_failures:
                saved = self.session.recorder.save(created_utc=datetime.now(timezone.utc).isoformat(),
                                                   success=success)
                if saved is not None and success:
                    if self.session.appearance is not None:
                        self.session.appearance.mark_saved()
                    self._success_count += 1
                tag = "💾저장" if saved else "빈에피소드"
                print(f"  [auto] ep{self._episode_count} {reason} → {tag}")
            else:
                self.session.recorder.discard()
                print(f"  [auto] ep{self._episode_count} {reason} → discard")
        else:
            if success:
                self._success_count += 1                 # 기록 off — task 성공으로 집계
            print(f"  [auto] ep{self._episode_count} {reason} → (기록off{' 성공' if success else ''})")
        self._failure_reason = None
        self._enter_phase(PHASE_COOLDOWN, step)

    def _start_next_episode(self, step):
        """양팔 home이 확인된 완료 episode 뒤에만 다음 random base spawn을 적용한다."""
        if self.session.record_active:
            self.session.recorder.discard()
        self._failure_reason = None
        self._rehome_attempts = 0
        if self.left_observation is None:
            if self._home_reached():
                self._after_rehome(step)
            else:
                self._stop_for_home_failure(
                    step, "next episode 전 right home drift"
                )
            return
        home_valid, home_diag = self._bimanual_home_valid(
            require_upper_body_home=False
        )
        if not home_valid:
            self._stop_for_home_failure(
                step,
                "next episode 전 home drift "
                f"{self._format_home_diag(home_diag)}",
            )
            return
        self._after_rehome(step)

    def _after_rehome(self, step):
        """REHOME 완료(또는 상한 초과) → 씬/로봇 초기화 → SETTLE.
        재스폰은 base 만 재배치(reset_arm_joints=False — 관절 텔레포트 금지, _start_next_episode 참조).
        로봇 배치는 재샘플(SpawnAxis 범위면 랜덤, 스칼라/CLI override 면 고정)."""
        self.session.reset_episode_scene(reset_arm_joints=False)
        self._appearance_recording_pending = False
        # Head command/target은 새 episode의 button gaze가 queue될 때까지 유지한다.
        # 성공 결과를 home pose로 덮지 않으며, base-only respawn 뒤 새 live pose로
        # 다음 button gaze 해를 계산한다.
        self._head_alignment_context = None
        self._episode_recording_kwargs = None
        self._episode_press_depth_mm = None
        if self.left_observation is not None:
            self._prepare_left_episode()
        self._enter_phase(PHASE_SETTLE, step)

    # ── 판정 헬퍼 ──
    def _press_detected(self) -> bool:
        """현재 고정 목표인 ``hall_up:<start_floor>``가 실제 접수됐는지 판정."""
        elevator = self.session.elevator
        return expected_hall_call_detected(
            elevator.state.name, elevator.accepted_hall_call,
            self._button_role, self._button_key,
        )

    def _home_reached(self) -> bool:
        """Check the right physical TCP against the exact-joint-home Cartesian reference."""
        if self._home_ee_pose is None:
            return True
        return self._ee_reached(self._home_ee_pose, self.motion.home_pos_tol,
                                self.motion.home_ori_tol_deg)

    def _base_pose(self):
        """live PhysX articulation root pose(world)=FFW ``base_link`` pose."""
        root_position = self.session.robot.data.root_pos_w[0]
        root_quaternion = self.session.robot.data.root_quat_w[0]
        return (
            tuple(float(value) for value in root_position.tolist()),
            tuple(float(value) for value in root_quaternion.tolist()),
        )

    @staticmethod
    def _usd_authored_pose(prim):
        """Read an authored pose only for deriving a fixed child SE(3)."""
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        translation = matrix.ExtractTranslation()
        quaternion = matrix.ExtractRotationQuat()
        imaginary = quaternion.GetImaginary()
        return (
            tuple(float(translation[index]) for index in range(3)),
            (
                float(quaternion.GetReal()),
                float(imaginary[0]),
                float(imaginary[1]),
                float(imaginary[2]),
            ),
        )

    def _compute_head2_to_camera_pose(self):
        """Derive fixed head_link2→+X-forward camera pose from authored locals.

        Articulated world motion is never read from USD. Only the fixed
        relative transform is derived; runtime world pose comes from PhysX.
        """
        head2_path = self._find_link_prim(
            self.head_observation.head2_body_name
        )
        camera = self.session.cameras[self.head_observation.camera_name]
        camera_path = str(camera.cfg.prim_path)
        head2_prim = self.stage.GetPrimAtPath(head2_path)
        camera_prim = self.stage.GetPrimAtPath(camera_path)
        if not head2_prim.IsValid() or not camera_prim.IsValid():
            raise SystemExit(
                f"head/camera fixed transform prim 없음: {head2_path}, {camera_path}"
            )
        head2_to_opengl_camera = relative_pose(
            self._usd_authored_pose(head2_prim),
            self._usd_authored_pose(camera_prim),
        )
        # OpenGL camera axes(-Z forward,+X right,+Y up) -> collector camera
        # axes(+X forward,+Y left,+Z up).
        opengl_to_world_camera = (
            (0.0, 0.0, 0.0),
            (0.5, -0.5, 0.5, 0.5),
        )
        return compose_pose(
            head2_to_opengl_camera, opengl_to_world_camera
        )

    def _world_bound_center(self, prim_path):
        """Center of one static physical screen/lens geometry in world."""
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise RuntimeError(f"head observation target prim 없음: {prim_path}")
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            includedPurposes=[
                UsdGeom.Tokens.default_,
                UsdGeom.Tokens.render,
            ],
        )
        world_range = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if world_range.IsEmpty():
            raise RuntimeError(
                f"head observation target geometry bbox 비어있음: {prim_path}"
            )
        minimum = world_range.GetMin()
        maximum = world_range.GetMax()
        return tuple(
            float((minimum[index] + maximum[index]) * 0.5)
            for index in range(3)
        )

    def _head1_pose(self):
        if self._head1_body_index is None:
            raise RuntimeError("head_link1 body가 bind되지 않았습니다")
        position = self.session.robot.data.body_pos_w[0, self._head1_body_index]
        quaternion = self.session.robot.data.body_quat_w[
            0, self._head1_body_index
        ]
        return (
            tuple(float(value) for value in position.tolist()),
            tuple(float(value) for value in quaternion.tolist()),
        )

    def _head2_pose(self):
        if self._head2_body_index is None:
            raise RuntimeError("head_link2 body가 bind되지 않았습니다")
        position = self.session.robot.data.body_pos_w[0, self._head2_body_index]
        quaternion = self.session.robot.data.body_quat_w[
            0, self._head2_body_index
        ]
        return (
            tuple(float(value) for value in position.tolist()),
            tuple(float(value) for value in quaternion.tolist()),
        )

    def _head_joint_positions(self):
        values = self.session.robot.data.joint_pos[
            0, self._head_joint_indices
        ]
        return tuple(float(value) for value in values.tolist())

    def _head_joint_reached(self):
        if self._head_goal_positions is None:
            return False
        current = self._head_joint_positions()
        return max(
            abs(current[index] - self._head_goal_positions[index])
            for index in range(2)
        ) <= self.head_observation.joint_tolerance_rad

    def _head_camera_pose(self):
        if self._head2_to_camera_pose is None:
            raise RuntimeError("head2→camera fixed transform이 없습니다")
        return compose_pose(self._head2_pose(), self._head2_to_camera_pose)

    def _head_camera_valid(self):
        if self._head_target_position is None:
            return True, {"target": "none"}
        camera = self.session.cameras[self.head_observation.camera_name]
        camera_pose = self._head_camera_pose()
        angle = optical_angle_deg(camera_pose, self._head_target_position)
        intrinsics = camera.data.intrinsic_matrices
        projection = None
        if intrinsics is not None:
            matrix = intrinsics[0]
            projection = project_target(
                camera_pose,
                self._head_target_position,
                (
                    float(matrix[0, 0].item()),
                    float(matrix[1, 1].item()),
                    float(matrix[0, 2].item()),
                    float(matrix[1, 2].item()),
                ),
            )
        height, width = camera.data.image_shape
        margin_x = width * self.head_observation.image_margin_ratio
        margin_y = height * self.head_observation.image_margin_ratio
        pixel_inside = (
            projection is not None
            and margin_x <= projection[0] <= width - margin_x
            and margin_y <= projection[1] <= height - margin_y
        )
        valid = (
            angle <= self.head_observation.optical_angle_tolerance_deg
            and pixel_inside
        )
        return valid, {
            "target": self._head_target_kind,
            "path": self._head_target_path,
            "angle_deg": angle,
            "pixel": projection,
            "image_shape": (height, width),
            "joint_positions": self._head_joint_positions(),
            "camera_pose": camera_pose,
        }

    @staticmethod
    def _log_head_camera_metrics(metrics):
        if metrics.get("target") == "none":
            print("  [camera_diag] cam_head target=none (home 유지)")
            return
        print(
            "  [camera_diag] cam_head→"
            f"{metrics['target']} angle={metrics['angle_deg']:.3f}deg "
            f"pixel={metrics['pixel']}/{metrics['image_shape']} "
            f"joints={tuple(round(value, 6) for value in metrics['joint_positions'])} "
            f"path={metrics['path']}"
        )

    # ── EE(end_effector) pose 판정 헬퍼 (Isaac FK; cyclo 도착신호 부재 대체) ──
    def _bind_ee_body(self):
        """config의 ee_link_prim을 articulation body index와 결합(sim.reset 이후 1회).

        관절은 PhysX/Fabric에서 움직이므로 runtime FK를 USD authored xform으로 읽으면 stale pose가 된다.
        도달 판정은 반드시 ArticulationData body tensor를 사용한다(docs/failures 2026-07-25).
        """
        # ArticulationData가 초기화 때 복사해 둔 이름을 사용한다. `robot.body_names`는
        # root PhysX shared_metatype를 다시 조회해 렌더/센서 초기화 구간에서 긴 stall을 만들 수 있다.
        body_names = list(self.session.robot.data.body_names)
        matches = [
            body_index
            for body_index, body_name in enumerate(body_names)
            if body_name == self.motion.ee_link_prim
        ]
        if len(matches) != 1:
            raise SystemExit(
                f"ee_link_prim articulation body는 정확히 1개여야: "
                f"name='{self.motion.ee_link_prim}' matches={matches} bodies={body_names}"
            )
        self._ee_body_index = matches[0]
        left_body_name = (
            self.left_observation.body_name
            if self.left_observation is not None
            else "arm_l_link7"
        )
        left_link7_matches = [
            body_index
            for body_index, body_name in enumerate(body_names)
            if body_name == left_body_name
        ]
        if len(left_link7_matches) != 1:
            raise SystemExit(
                "왼손목 카메라 기준 articulation body는 정확히 1개여야: "
                f"name='{left_body_name}' matches={left_link7_matches} bodies={body_names}"
            )
        self._left_link7_body_index = left_link7_matches[0]
        expected_left_joints = [f"arm_l_joint{index}" for index in range(1, 8)]
        missing_left_joints = [
            name for name in expected_left_joints
            if name not in self.session.robot.joint_names
        ]
        if missing_left_joints:
            raise SystemExit(
                f"왼팔 drift 판정 joint 없음: {missing_left_joints}"
            )
        self._left_joint_indices = [
            list(self.session.robot.joint_names).index(name)
            for name in expected_left_joints
        ]
        expected_right_joints = [f"arm_r_joint{index}" for index in range(1, 8)]
        missing_right_joints = [
            name for name in expected_right_joints
            if name not in self.session.robot.joint_names
        ]
        if missing_right_joints:
            raise SystemExit(
                f"오른팔 home 판정 joint 없음: {missing_right_joints}"
            )
        self._right_joint_indices = [
            list(self.session.robot.joint_names).index(name)
            for name in expected_right_joints
        ]
        if self.upper_body_home is not None:
            missing_upper_body_joints = [
                name
                for name in self.upper_body_home.joint_names
                if name not in self.session.robot.joint_names
            ]
            if missing_upper_body_joints:
                raise SystemExit(
                    "upper-body19 home 판정 joint 없음: "
                    f"{missing_upper_body_joints}"
                )
            self._upper_body_home_indices = [
                list(self.session.robot.joint_names).index(name)
                for name in self.upper_body_home.joint_names
            ]
        if self.head_observation is not None:
            head_body_indices = {}
            for body_name in (
                self.head_observation.head1_body_name,
                self.head_observation.head2_body_name,
            ):
                body_matches = [
                    body_index
                    for body_index, candidate in enumerate(body_names)
                    if candidate == body_name
                ]
                if len(body_matches) != 1:
                    raise SystemExit(
                        "head articulation body는 정확히 1개여야: "
                        f"name={body_name} matches={body_matches}"
                    )
                head_body_indices[body_name] = body_matches[0]
            self._head1_body_index = head_body_indices[
                self.head_observation.head1_body_name
            ]
            self._head2_body_index = head_body_indices[
                self.head_observation.head2_body_name
            ]
            missing_head_joints = [
                name
                for name in self.head_observation.joint_names
                if name not in self.session.robot.joint_names
            ]
            if missing_head_joints:
                raise SystemExit(
                    f"head observation joint 없음: {missing_head_joints}"
                )
            self._head_joint_indices = [
                list(self.session.robot.joint_names).index(name)
                for name in self.head_observation.joint_names
            ]
            self._head2_to_camera_pose = (
                self._compute_head2_to_camera_pose()
            )
        nominal_home_by_name = dict(
            zip(
                self.motion.home_joint_names,
                self.motion.home_joint_positions,
            )
        )
        missing_home_joints = [
            joint_name
            for joint_name in expected_left_joints + expected_right_joints
            if joint_name not in nominal_home_by_name
        ]
        if missing_home_joints:
            raise SystemExit(
                f"bimanual nominal home joint 없음: {missing_home_joints}"
            )
        self._left_home_joint_snapshot = tuple(
            nominal_home_by_name[joint_name]
            for joint_name in expected_left_joints
        )
        self._right_home_joint_snapshot = tuple(
            nominal_home_by_name[joint_name]
            for joint_name in expected_right_joints
        )
        # after_reset 안에서 PhysX tensor를 새로 materialize하면 렌더/센서 초기화와 경합해 stall할
        # 수 있다. offset tensor도 첫 물리 step 이후 _ee_pose()에서 body tensor와 함께 지연 생성한다.
        self._ee_offset_tensor = None
        self._ee_rotation_offset_tensor = None
        self._left_camera_offset_tensor = None
        self._left_camera_rotation_tensor = None
        print(
            f"=== auto: EE PhysX body index={self._ee_body_index} "
            f"name={self.motion.ee_link_prim} offset={tuple(self.motion.ee_offset)} "
            f"rotation_wxyz={tuple(self.motion.ee_rotation_offset_wxyz)} ==="
        )
        if self.left_observation is not None:
            print(
                "=== auto: left PhysX body→Cyclo controlled-link "
                f"offset={tuple(self.left_observation.body_to_controlled_link_offset)} "
                "rotation_wxyz="
                f"{tuple(self.left_observation.body_to_controlled_link_rotation_wxyz)} ==="
            )
        if self.head_observation is not None:
            print(
                "=== auto: head live PhysX bodies "
                f"{self.head_observation.head1_body_name}="
                f"{self._head1_body_index}, "
                f"{self.head_observation.head2_body_name}="
                f"{self._head2_body_index}; head2→cam_head="
                f"{self._head2_to_camera_pose} ==="
            )

    def _ee_pose(self):
        """현재 물리 TCP world pose = articulation body pose ∘ local TCP SE(3).

        `body_pos_w/body_quat_w`는 `robot.update()`가 갱신한 PhysX/Fabric 실시간 상태다.
        USD `ComputeLocalToWorldTransform()`은 런타임 관절 갱신을 반영하지 않을 수 있어 사용하지 않는다.
        반환 quaternion은 Isaac Lab 규약인 (w,x,y,z).
        """
        if self._ee_body_index is None:
            raise RuntimeError("EE articulation body가 아직 bind되지 않았습니다")
        body_position = self.session.robot.data.body_pos_w[0, self._ee_body_index]
        body_quaternion = self.session.robot.data.body_quat_w[0, self._ee_body_index]
        if self._ee_offset_tensor is None:
            self._ee_offset_tensor = body_position.new_tensor(self.motion.ee_offset)
            self._ee_rotation_offset_tensor = body_quaternion.new_tensor(
                self.motion.ee_rotation_offset_wxyz
            )
        tcp_position = body_position + quat_apply(body_quaternion, self._ee_offset_tensor)
        tcp_quaternion = quat_mul(body_quaternion, self._ee_rotation_offset_tensor)
        return (
            tuple(float(value) for value in tcp_position.tolist()),
            tuple(float(value) for value in tcp_quaternion.tolist()),
        )

    def _ee_reached(self, goal_pose, pos_tol, ori_tol_deg) -> bool:
        """현재 EE pose 가 goal_pose((pos, quat_wxyz)) 의 위치/자세 허용오차 내인지."""
        _cur_pos, _cur_quat, pos_error, ori_error_deg = self._ee_error(goal_pose)
        return pos_error <= pos_tol and ori_error_deg <= ori_tol_deg

    def _ee_error(self, goal_pose):
        """현재 물리 TCP와 goal의 pose 오차.

        반환: ``(current_pos, current_quat_wxyz, position_error_m, orientation_error_deg)``.
        timeout 진단과 도달 판정이 같은 계산 경로를 사용해 로그/판정 불일치를 막는다.
        """
        goal_pos, goal_quat = goal_pose
        cur_pos, cur_quat = self._ee_pose()
        pos_error = math.sqrt(sum((cur_pos[axis] - goal_pos[axis]) ** 2 for axis in range(3)))
        ori_error_deg = _quat_angle_deg(cur_quat, goal_quat)
        return cur_pos, cur_quat, pos_error, ori_error_deg

    def _log_ee_convergence(self, label, goal_pose, pos_tol, ori_tol_deg):
        """timeout 시 물리 TCP goal/current/error를 한 줄로 기록(정상 step 로그 폭증 방지)."""
        goal_pos, goal_quat = goal_pose
        cur_pos, cur_quat, pos_error, ori_error_deg = self._ee_error(goal_pose)
        format_vector = lambda values: "(" + ",".join(f"{value:+.6f}" for value in values) + ")"
        print(
            f"  [auto][ee_diag] {label} "
            f"sample_seed={self._current_sample_seed} "
            f"sample_index={self._current_sample_index} "
            f"goal_pos={format_vector(goal_pos)} "
            f"current_pos={format_vector(cur_pos)} "
            f"pos_error={pos_error:.6f}m/tol={pos_tol:.6f}m "
            f"goal_quat_wxyz={format_vector(goal_quat)} "
            f"current_quat_wxyz={format_vector(cur_quat)} "
            f"ori_error={ori_error_deg:.3f}deg/tol={ori_tol_deg:.3f}deg"
        )

    def _left_body_pose(self):
        """live PhysX fixed-joint 병합 body world pose."""
        if self._left_link7_body_index is None:
            raise RuntimeError("왼손목 articulation body가 아직 bind되지 않았습니다")
        body_position = self.session.robot.data.body_pos_w[0, self._left_link7_body_index]
        body_quaternion = self.session.robot.data.body_quat_w[0, self._left_link7_body_index]
        return (
            tuple(float(value) for value in body_position.tolist()),
            tuple(float(value) for value in body_quaternion.tolist()),
        )

    def _left_camera_pose(self):
        """live link7 pose와 검증된 fixed SE(3)를 합성한 camera optical world pose."""
        if self.left_observation is not None:
            camera_offset = self.left_observation.camera_offset
            camera_rotation = self.left_observation.camera_rotation_wxyz
        else:
            camera_offset = _LEFT_WRIST_CAMERA_OFFSET
            camera_rotation = _LEFT_WRIST_CAMERA_ROTATION_WXYZ
        body_position = self.session.robot.data.body_pos_w[0, self._left_link7_body_index]
        body_quaternion = self.session.robot.data.body_quat_w[0, self._left_link7_body_index]
        if self._left_camera_offset_tensor is None:
            self._left_camera_offset_tensor = body_position.new_tensor(camera_offset)
            self._left_camera_rotation_tensor = body_quaternion.new_tensor(
                camera_rotation
            )
        camera_position = body_position + quat_apply(
            body_quaternion, self._left_camera_offset_tensor
        )
        camera_quaternion = quat_mul(
            body_quaternion, self._left_camera_rotation_tensor
        )
        return (
            tuple(float(value) for value in camera_position.tolist()),
            tuple(float(value) for value in camera_quaternion.tolist()),
        )

    def _left_body_reached(self):
        """PhysX 병합 body가 camera에서 역산한 body 목표에 도달했는지 판정."""
        if self._left_body_goal is None:
            return False
        position_error, orientation_error = pose_error(
            self._left_body_pose(), self._left_body_goal
        )
        return (
            position_error <= self.left_observation.reach_pos_tol
            and orientation_error <= self.left_observation.reach_ori_tol_deg
        )

    def _left_joint_positions(self):
        values = self.session.robot.data.joint_pos[0, self._left_joint_indices]
        return tuple(float(value) for value in values.tolist())

    def _right_joint_positions(self):
        values = self.session.robot.data.joint_pos[0, self._right_joint_indices]
        return tuple(float(value) for value in values.tolist())

    def _left_joint_drift(self):
        if self._left_lock_joint_snapshot is None:
            return math.inf
        current = self._left_joint_positions()
        return max(
            abs(current[index] - self._left_lock_joint_snapshot[index])
            for index in range(len(current))
        )

    @staticmethod
    def _joint_snapshot_error(current, reference):
        if current is None or reference is None or len(current) != len(reference):
            return math.inf
        return max(
            abs(current[index] - reference[index])
            for index in range(len(current))
        )

    def _nominal_joint_home_valid(self, *, require_upper_body_home=False):
        """Check exact arm home; bootstrap may additionally require canonical upper19."""
        left_error = self._joint_snapshot_error(
            self._left_joint_positions(), self._left_home_joint_snapshot
        )
        right_error = self._joint_snapshot_error(
            self._right_joint_positions(), self._right_home_joint_snapshot
        )
        tolerance = self.left_observation.home_joint_tol_rad
        upper_body_error = self._upper_body_home_error()
        upper_body_tolerance = (
            self.upper_body_home.tolerance_rad
            if self.upper_body_home is not None
            else tolerance
        )
        upper_body_valid = (
            not require_upper_body_home
            or upper_body_error <= upper_body_tolerance
        )
        return (
            left_error <= tolerance
            and right_error <= tolerance
            and upper_body_valid,
            {
                "left_joint": left_error,
                "right_joint": right_error,
                "upper_body_joint": upper_body_error,
                "upper_body_tolerance": upper_body_tolerance,
                "upper_body_required": bool(require_upper_body_home),
            },
        )

    def _upper_body_home_error(self):
        if self.upper_body_home is None:
            return 0.0
        current = self.session.robot.data.joint_pos[
            0, self._upper_body_home_indices
        ]
        current_values = tuple(float(value) for value in current.tolist())
        return self._joint_snapshot_error(
            current_values, self.upper_body_home.joint_positions
        )

    def _format_joint_home_diag(self, diag):
        return (
            f"joint_error(L/R)={diag['left_joint']:.6f}/"
            f"{diag['right_joint']:.6f}rad/"
            f"{self.left_observation.home_joint_tol_rad:.6f}rad "
            f"upper19_diag={diag['upper_body_joint']:.6f}/"
            f"{diag['upper_body_tolerance']:.6f}rad "
            f"(required={diag['upper_body_required']})"
        )

    def _capture_bimanual_home(self):
        """Exact configured joint home에서 Cartesian 기준을 캡처·현재 base로 갱신한다."""
        joints_valid, joint_diag = self._nominal_joint_home_valid(
            require_upper_body_home=False
        )
        if not joints_valid:
            raise RuntimeError(
                "nominal joint home 미도달 상태에서 Cartesian home 캡처 거부: "
                f"{self._format_joint_home_diag(joint_diag)}"
            )
        base_pose = self._base_pose()
        body_to_controlled_link = (
            tuple(self.left_observation.body_to_controlled_link_offset),
            tuple(self.left_observation.body_to_controlled_link_rotation_wxyz),
        )
        if self._right_home_base_pose is None:
            current_right_home = self._ee_pose()
            current_left_body_home = self._left_body_pose()
            current_left_link_home = compose_pose(
                current_left_body_home, body_to_controlled_link
            )
            self._right_home_base_pose = relative_pose(
                base_pose, current_right_home
            )
            self._left_home_body_base_pose = relative_pose(
                base_pose, current_left_body_home
            )
            self._left_home_link_base_pose = relative_pose(
                base_pose, current_left_link_home
            )
        self._home_ee_pose = compose_pose(
            base_pose, self._right_home_base_pose
        )
        self._left_home_body_pose = compose_pose(
            base_pose, self._left_home_body_base_pose
        )
        self._left_home_link_pose = compose_pose(
            base_pose, self._left_home_link_base_pose
        )
        print(
            "  [auto] 양팔 configured nominal home 목표 갱신 "
            f"left_joints={tuple(round(value, 4) for value in self._left_home_joint_snapshot)} "
            f"right_joints={tuple(round(value, 4) for value in self._right_home_joint_snapshot)} "
            f"upper19_error={self._upper_body_home_error():.6f}rad"
        )

    def _bimanual_home_valid(self, *, require_upper_body_home=False):
        """Check exact arm home; head/result gaze is independent after bootstrap."""
        if (
            self._home_ee_pose is None
            or self._left_home_body_pose is None
            or self._left_home_joint_snapshot is None
            or self._right_home_joint_snapshot is None
        ):
            return False, {
                "right_pose": False,
                "left_pos": math.inf,
                "left_ori": math.inf,
                "left_joint": math.inf,
                "right_joint": math.inf,
                "upper_body_joint": math.inf,
                "upper_body_required": bool(require_upper_body_home),
            }
        left_pos_error, left_ori_error = pose_error(
            self._left_body_pose(), self._left_home_body_pose
        )
        left_joint_error = self._joint_snapshot_error(
            self._left_joint_positions(), self._left_home_joint_snapshot
        )
        right_joint_error = self._joint_snapshot_error(
            self._right_joint_positions(), self._right_home_joint_snapshot
        )
        upper_body_joint_error = self._upper_body_home_error()
        right_pose_reached = self._home_reached()
        diag = {
            "right_pose": right_pose_reached,
            "left_pos": left_pos_error,
            "left_ori": left_ori_error,
            "left_joint": left_joint_error,
            "right_joint": right_joint_error,
            "upper_body_joint": upper_body_joint_error,
            "upper_body_required": bool(require_upper_body_home),
        }
        valid = (
            right_pose_reached
            and left_pos_error <= self.left_observation.reach_pos_tol
            and left_ori_error <= self.left_observation.reach_ori_tol_deg
            and left_joint_error <= self.left_observation.home_joint_tol_rad
            and right_joint_error <= self.left_observation.home_joint_tol_rad
            and (
                not require_upper_body_home
                or self.upper_body_home is None
                or upper_body_joint_error
                <= self.upper_body_home.tolerance_rad
            )
        )
        return valid, diag

    def _format_home_diag(self, diag):
        return (
            f"right_pose={diag['right_pose']} "
            f"left_pose={diag['left_pos']:.6f}m/{diag['left_ori']:.3f}deg "
            f"joint_error(L/R)={diag['left_joint']:.6f}/"
            f"{diag['right_joint']:.6f}rad/"
            f"{self.left_observation.home_joint_tol_rad:.6f}rad "
            f"upper19_diag={diag['upper_body_joint']:.6f}/"
            f"{(self.upper_body_home.tolerance_rad if self.upper_body_home else 0.0):.6f}rad "
            f"(required={diag['upper_body_required']})"
        )

    def _left_observation_metadata(self):
        metrics = self._left_locked_camera_metrics
        if metrics is None or self._left_lock_joint_drift is None:
            raise RuntimeError(
                "left observation 잠금 검증값이 없습니다"
            )
        if metrics["pixel_u"] is None or metrics["pixel_v"] is None:
            raise RuntimeError(
                "left observation target pixel이 유효하지 않습니다"
            )
        return [
            metrics["distance"],
            metrics["angle_deg"],
            metrics["pixel_u"],
            metrics["pixel_v"],
            self._left_lock_joint_drift,
        ]

    def _store_left_observation_metadata(self):
        if (
            self.session.record_active
            and self.session.recorder is not None
            and self.session.recorder.recording
        ):
            self.session.recorder.set_left_observation_metrics(
                self._left_observation_metadata()
            )

    def _spawn_episode_metadata(self, *, include_left_observation=True):
        """요청 spawn, live root, 잠금 완료 관측값을 recorder용 vector로 만든다."""
        spawn = self.session.last_spawn
        if spawn is None:
            raise RuntimeError("episode 시작 전 spawn metadata가 없습니다")
        root_position = self.session.robot.data.root_pos_w[0]
        root_quaternion = self.session.robot.data.root_quat_w[0]
        metadata = {
            "spawn_parameters": [
                spawn["standoff"],
                spawn["lateral"],
                spawn["yaw_rad"],
            ],
            "spawn_pose_requested": (
                list(spawn["position"]) + list(spawn["quaternion_wxyz"])
            ),
            "spawn_pose_actual": (
                [float(value) for value in root_position.tolist()]
                + [float(value) for value in root_quaternion.tolist()]
            ),
            "left_observation_metrics": None,
        }
        if self.left_observation is not None and include_left_observation:
            metadata["left_observation_metrics"] = (
                self._left_observation_metadata()
            )
        return metadata

    def _left_camera_metrics(self):
        """버튼 중심에 대한 live 카메라 거리·광학축·픽셀 계측."""
        camera_name = (
            self.left_observation.camera_name
            if self.left_observation is not None
            else "cam_left_wrist"
        )
        camera = self.session.cameras.get(camera_name)
        if camera is None:
            raise RuntimeError(f"왼손목 카메라가 생성되지 않았습니다: {camera_name}")

        geometry = self._press_target_geometry()
        camera_pose = self._left_camera_pose()
        camera_position_values, camera_quaternion_values = camera_pose
        body_position = self.session.robot.data.body_pos_w[0, self._left_link7_body_index]
        camera_position = body_position.new_tensor(camera_position_values)
        camera_quaternion = body_position.new_tensor(camera_quaternion_values)
        target_position = camera_position.new_tensor(tuple(geometry.front_center))
        target_delta_world = target_position - camera_position
        distance = float(target_delta_world.norm().item())
        target_direction = target_delta_world / max(distance, 1e-9)
        camera_forward = quat_apply(
            camera_quaternion, camera_position.new_tensor((1.0, 0.0, 0.0))
        )
        dot = float((camera_forward * target_direction).sum().clamp(-1.0, 1.0).item())
        angular_error_deg = math.degrees(math.acos(dot))

        target_camera = quat_apply_inverse(camera_quaternion, target_delta_world)
        forward_depth = float(target_camera[0].item())
        pixel_text = "behind"
        pixel_u = None
        pixel_v = None
        pixel_inside = False
        if forward_depth > 1e-9 and camera.data.intrinsic_matrices is not None:
            intrinsics = camera.data.intrinsic_matrices[0]
            pixel_u = float(
                intrinsics[0, 2].item()
                - intrinsics[0, 0].item() * target_camera[1].item() / forward_depth
            )
            pixel_v = float(
                intrinsics[1, 2].item()
                - intrinsics[1, 1].item() * target_camera[2].item() / forward_depth
            )
            pixel_text = f"({pixel_u:.1f},{pixel_v:.1f})/{camera.data.image_shape[::-1]}"
            height, width = camera.data.image_shape
            fraction = (
                self.left_observation.center_fraction
                if self.left_observation is not None
                else 1.0
            )
            center_u = float(intrinsics[0, 2].item())
            center_v = float(intrinsics[1, 2].item())
            pixel_inside = (
                abs(pixel_u - center_u) <= width * fraction * 0.5
                and abs(pixel_v - center_v) <= height * fraction * 0.5
            )
        return {
            "distance": distance,
            "angle_deg": angular_error_deg,
            "pixel_u": pixel_u,
            "pixel_v": pixel_v,
            "pixel_inside": pixel_inside,
            "pixel_text": pixel_text,
            "camera_pose": camera_pose,
            "camera_forward": tuple(float(value) for value in camera_forward.tolist()),
            "target_camera": tuple(float(value) for value in target_camera.tolist()),
            "target_position": tuple(float(value) for value in target_position.tolist()),
        }

    def _left_camera_valid(self):
        metrics = self._left_camera_metrics()
        if self._reference_camera_distance is None:
            return False, metrics
        distance_ok = (
            abs(metrics["distance"] - self._reference_camera_distance)
            <= self.left_observation.distance_tol
        )
        angle_ok = (
            metrics["angle_deg"] <= self.left_observation.camera_angle_tol_deg
        )
        return (
            distance_ok and angle_ok and metrics["pixel_inside"],
            metrics,
        )

    def _log_left_alignment_timeout(self):
        body_position_error, body_orientation_error = pose_error(
            self._left_body_pose(), self._left_body_goal
        )
        camera_valid, metrics = self._left_camera_valid()
        print(
            "  [auto][left_diag] convergence_timeout "
            f"physx_body_pos_error={body_position_error:.6f}m/"
            f"{self.left_observation.reach_pos_tol:.6f}m "
            f"physx_body_ori_error={body_orientation_error:.3f}deg/"
            f"{self.left_observation.reach_ori_tol_deg:.3f}deg "
            f"camera_valid={camera_valid} distance={metrics['distance']:.4f}m "
            f"reference={self._reference_camera_distance:.4f}m "
            f"angle={metrics['angle_deg']:.3f}deg/"
            f"{self.left_observation.camera_angle_tol_deg:.3f}deg "
            f"pixel={metrics['pixel_text']}"
        )

    def _log_left_reference_timeout(self):
        """home→reference bootstrap 수렴 실패를 camera 기준 계측 전에도 진단한다."""
        body_position_error, body_orientation_error = pose_error(
            self._left_body_pose(), self._left_body_goal
        )
        print(
            "  [auto][left_diag] reference_convergence_timeout "
            f"physx_body_pos_error={body_position_error:.6f}m/"
            f"{self.left_observation.reach_pos_tol:.6f}m "
            f"physx_body_ori_error={body_orientation_error:.3f}deg/"
            f"{self.left_observation.reach_ori_tol_deg:.3f}deg"
        )

    def _log_left_wrist_target_view(self, metrics=None):
        """잠금 완료 후 에피소드별 live camera→button 프레이밍을 기록한다."""
        if metrics is None:
            metrics = self._left_camera_metrics()
        camera_position, camera_quaternion = metrics["camera_pose"]
        print(
            "  [camera_diag] cam_left_wrist→"
            f"{self._button_role}:{self._button_key} "
            f"distance={metrics['distance']:.4f}m "
            f"angle={metrics['angle_deg']:.3f}deg "
            f"target_pixel={metrics['pixel_text']} "
            f"camera_pos={tuple(round(value, 6) for value in camera_position)} "
            f"camera_quat_wxyz={tuple(round(value, 6) for value in camera_quaternion)} "
            f"camera_forward={tuple(round(value, 6) for value in metrics['camera_forward'])} "
            f"target_camera={tuple(round(value, 6) for value in metrics['target_camera'])} "
            f"target_pos={tuple(round(value, 6) for value in metrics['target_position'])} "
            f"spawn={self.session.last_spawn}"
        )

    # ── 앞면 접촉 geometry(앞면 보정 + shape-agnostic bbox half-extent) ──
    def _press_target_geometry(self) -> PressGeometry:
        """누름 대상 버튼 body prim → 앞 접촉면 중심 + 법선 + 2축 in-plane half-extent(world).

        §3: button_geometry 는 body 中心 → 앞면은 +body.depth/2. bbox 코너를 법선/in-plane 축에 사영해
        앞면 오프셋·half-extent 를 robust 하게 구함(scale/orientation 무관, shape-agnostic).
        """
        body_path = self.session.ev.buttons.body_path_for(self._button_role, self._button_key)
        if body_path is None:
            raise SystemExit(f"누름 버튼 body 없음: {self._button_role}:{self._button_key}")
        body_prim = self.stage.GetPrimAtPath(body_path)
        world_xform = UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        # 버튼 local 축(±Y=법선, X/Z=in-plane) → world.
        normal = world_xform.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0)).GetNormalized()
        axis_u = world_xform.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0)).GetNormalized()
        axis_v = world_xform.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)).GetNormalized()

        # local extent(자식 mesh 포함) 8 코너 → world → 중심·사영.
        # body 가 Xform(자식 mesh 보유)이거나 extent 미author된 mesh 면 GetExtentAttr()=None 이므로,
        # BBoxCache.ComputeUntransformedBound 로 body 로컬 공간의 bbox(자손 geometry 포함)를 구한다.
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            includedPurposes=[UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        local_range = bbox_cache.ComputeUntransformedBound(body_prim).ComputeAlignedRange()
        if local_range.IsEmpty():
            raise SystemExit(f"버튼 body bbox 비어있음(geometry 없음): {body_path}")
        local_min, local_max = local_range.GetMin(), local_range.GetMax()
        corners_world = []
        for corner_x in (local_min[0], local_max[0]):
            for corner_y in (local_min[1], local_max[1]):
                for corner_z in (local_min[2], local_max[2]):
                    corners_world.append(world_xform.Transform(Gf.Vec3d(corner_x, corner_y, corner_z)))
        center_world = Gf.Vec3d(0.0, 0.0, 0.0)
        for corner in corners_world:
            center_world += corner
        center_world /= float(len(corners_world))

        proj_normal = [Gf.Dot(corner - center_world, normal) for corner in corners_world]
        proj_u = [Gf.Dot(corner - center_world, axis_u) for corner in corners_world]
        proj_v = [Gf.Dot(corner - center_world, axis_v) for corner in corners_world]
        front_offset = max(proj_normal)                       # +법선 최전방 = 앞 접촉면
        half_u = max(abs(value) for value in proj_u)
        half_v = max(abs(value) for value in proj_v)
        front_center = center_world + normal * front_offset

        # 🔴 normal(버튼 local +Y)은 앞(누름)면이 있는 바깥쪽=로봇을 향하는 outward 법선.
        #   front_center 는 이 outward 로 앞면을 올바로 잡는다. 하지만 sampler 의 inward_normal 은
        #   '버튼 안쪽(누르는) 방향' = front 면에서 body 속으로 = **-normal** 이어야 한다.
        #   여기서 outward(+Y)를 그대로 넘기면 EE 의 approach축(Z)이 버튼 바깥(로봇 쪽)을 향해 정렬돼
        #   팔이 손목을 뒤로 꺾어야 하는 도달불가 자세가 되고 move_group IK/plan 이 전부 실패한다
        #   (robot docs/failures: standoff IK 불가). → 부호 반전해서 inward 로 반환.
        inward_normal = -normal
        return PressGeometry(
            front_center=(front_center[0], front_center[1], front_center[2]),
            normal=(inward_normal[0], inward_normal[1], inward_normal[2]),
            axis_u=(axis_u[0], axis_u[1], axis_u[2]),
            axis_v=(axis_v[0], axis_v[1], axis_v[2]),
            half_u=half_u, half_v=half_v,
        )

    # ── 로봇 하위에서 이름으로 링크 prim 찾기 ──
    def _find_link_prim(self, link_name: str):
        """ROBOT_PRIM 하위에서 이름이 link_name 인 prim 경로 반환(planning frame = omy_link0)."""
        robot_root = self.stage.GetPrimAtPath(ROBOT_PRIM)
        if not robot_root or not robot_root.IsValid():
            return None
        for prim in Usd.PrimRange(robot_root):
            if prim.GetName() == link_name:
                return str(prim.GetPath())
        return None
