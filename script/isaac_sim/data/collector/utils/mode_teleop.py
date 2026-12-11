"""mode_teleop.py — collector teleop(robot) 모드 모듈.

기본 FFW_SG2 프로필에서 LeaderRuntime이 리더 어댑터의 상체 및 주행 명령을 적용한다.
로봇 USD와 관절·카메라는 collector.yaml의 common.robot에서 선택한다. leader.enabled가
꺼진 프로필에서는 command_topic의 JointState 명령으로 관절을 구동할 수 있다.
키보드로 녹화 시작·저장·폐기를 제어하며 EpisodeRecorder가 HDF5 파일을 작성한다.

⚠️ AppLauncher 기동 후에만 import (isaaclab/pxr/isaacsim/omni 의존).
"""
import math
from datetime import datetime, timezone

import omni.timeline

# 로봇 공통 기계부(스폰·필터·카메라·브리지·레코더·캡처·리셋)는 RobotSession 이 소유.
# TeleopMode 는 이를 보유(합성)하고, warmup/pre_step 의 home 고정에 hold_robot 만 직접 쓴다.
from mode_utils import RobotSession, hold_robot


class TeleopMode:
    """teleop(robot) 모드 — RobotSession(공통 기계부) 보유(합성) + teleop 고유(키 1/2 수집).

    (상속→합성 리팩터 — 상속 base(TeleopRobotMode) 대신 RobotSession 합성. 구조 = utils/MODES.md.
     코어 계약을 session 위임으로 구현. 키 동작은 현행 보존 — 키보드 스킴 개정은 Phase K.)

    수명주기(코어가 순서대로 호출):
      spawn() → bind_scene() → [sim.reset] → after_reset() → [warmup: warmup_hold/update]
      → play_timeline() → 매 step: pre_step / update / hud_line / handle_step
    """

    def __init__(self, run, args_cli, stage, sim_dt):
        self.run = run
        self.args = args_cli
        self.session = RobotSession(run, args_cli, stage, sim_dt)
        self.leader = None
        self.session.leader_enabled = run.leader.enabled
        self.session.mobile_enabled = run.leader.enabled and run.leader.mobile
        if run.leader.enabled and args_cli.no_arm_bridge:
            raise ValueError('leader teleop cannot be combined with --no-arm-bridge')
        if self.session.mobile_enabled:
            from config_loader import MobileRecordSpec
            run.robot.mobile = MobileRecordSpec(
                names=('linear_x', 'linear_y', 'angular_z'), command=(0.0, 0.0, 0.0))
            run.robot.robot_type = 'ffw_sg2_full_body22'
        self._record_pending = False

    # ── 코어 계약 (session 위임) ──
    def spawn(self, hall_geo, start_floor):
        self.session.spawn_robot(hall_geo, start_floor)

    def bind_scene(self, ev, elevator, floors, start_floor, target_floor):
        self.session.bind_scene(ev, elevator, floors, start_floor, target_floor)

    def after_reset(self):
        self.session.init_robot_validate_joints()
        if self.run.leader.enabled:
            from leader_runtime import LeaderRuntime
            self.leader = LeaderRuntime(self.session)
        self.session.setup_recorder()
        if self.session.record_active:
            print("=== 수집 활성 | 1=녹화 시작 2=저장 3=폐기 (녹화 자동 시작 안 함) ===")

    def warmup_hold(self):
        hold_robot(self.session.robot)

    def update(self):
        self.session.robot.update(self.session.sim_dt)

    def play_timeline(self):
        # ROS2 팔 브리지의 OnPlaybackTick 은 timeline play 중일 때만 fire → 명시적 play.
        if not self.args.no_arm_bridge:
            omni.timeline.get_timeline_interface().play()

    def pre_step(self):
        """리더 명령을 적용한다. 브리지를 끈 디버그 실행에서는 home 자세를 유지한다."""
        if self.leader is not None:
            self.leader.step()
        elif self.args.no_arm_bridge:
            hold_robot(self.session.robot)

    def hud_line(self, step, cabin_z):
        elevator = self.session.elevator
        arm_src = ("leader→상체+모바일" if self.session.mobile_enabled else
                   "leader→상체" if self.leader is not None else
                   "arm home" if self.args.no_arm_bridge else "arm←ROS2 teleop")
        print(f"{elevator.state.value:13s} {step:6d}  z={cabin_z:7.2f}  "
              f"({arm_src})  dest={elevator._dest_floor or '-'}")

    @property
    def record_active(self):
        return self.session.record_active

    def handle_step(self, step, oneshot):
        """엘리베이터는 로봇 팔(ROS2 teleop)이 버튼을 눌러 구동. 여기서는 캡처 + 키 1/2/3(녹화 제어)만.
        루프: 1(녹화 시작) → 운행 → 2(저장) | 3(폐기) → [자동 리셋·재스폰] → 1 …
          · K1: 녹화는 자동 시작 아님 — 키1 로만 begin. 이미 녹화 중이면 무시.
          · K3: 저장·폐기 직후 reset_episode_scene() 자동 호출(다음 take 는 fresh 씬에서 키1)."""
        session, run = self.session, self.run
        # (a) 캡처 — record_hz 다운샘플(60Hz → record.hz). 기록 중일 때만.
        session.capture_frame(step)

        if self._record_pending and (oneshot['rec_save'] or oneshot['rec_discard']):
            oneshot['rec_save'] = oneshot['rec_discard'] = False
            self._reset_after_take()
            print('=== 준비 중인 녹화 시작 취소 — 저장 프레임 없음 ===')
            return

        # (b) 1 → 녹화 시작(현재 씬). 자동 시작 아님(K1). 이미 녹화 중이면 무시.
        if oneshot["rec_start"]:
            oneshot["rec_start"] = False
            if not session.record_active:
                print("=== (수집 비활성 — output_dir 설정 + 카메라/joints 필요) ===")
            elif session.recorder.recording:
                print("=== (이미 녹화 중 — 무시) ===")
            else:
                self._record_pending = True

        if self._record_pending and session.appearance_ready():
            session.recorder.begin(session.start_floor, session.target_floor, run.seed,
                                   appearance=session.appearance_metadata())
            self._record_pending = False
            print(f"=== ⏺ 녹화 시작 — {session.start_floor}→{session.target_floor} | 2=저장 3=폐기 ===")

        # (c) 2 → 데이터 저장 + 자동 리셋·재스폰(K3).
        if oneshot["rec_save"]:
            oneshot["rec_save"] = False
            if session.record_active and session.recorder.recording:
                saved = session.recorder.save(created_utc=datetime.now(timezone.utc).isoformat())
                if saved is not None:
                    print(f"=== 💾 저장: {saved.name} → {saved} ===")
                else:
                    print("=== (빈 에피소드 — 저장 안 함; 프레임 0) ===")
                self._reset_after_take()
            else:
                print("=== (녹화 중 아님 — 1 로 녹화 시작) ===")

        # (d) 3 → 데이터 폐기 + 자동 리셋·재스폰(K3).
        if oneshot["rec_discard"]:
            oneshot["rec_discard"] = False
            if session.record_active and session.recorder.recording:
                session.recorder.discard()
                print("=== 🗑 폐기 ===")
                self._reset_after_take()
            else:
                print("=== (녹화 중 아님 — 1 로 녹화 시작) ===")

    def _reset_after_take(self):
        """저장/폐기 직후 환경 초기 복원(재스폰 재샘플). 녹화는 자동 시작 안 함(K1) — 다음 take 는 키1."""
        self._record_pending = False
        standoff, lateral, yaw_rad = self.session.reset_episode_scene(
            reset_arm_joints=self.leader is None)
        if self.leader is not None:
            self.leader.reset()
        print(f"=== 🔄 자동 리셋·재스폰 — 1=녹화 시작 | standoff={standoff:.2f} "
              f"lateral={lateral:+.2f} yaw={math.degrees(yaw_rad):.0f}° ===")
