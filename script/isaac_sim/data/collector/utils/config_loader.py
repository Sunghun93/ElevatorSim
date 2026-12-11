"""config_loader — building.yaml / collector.yaml / robot_interface.yaml 로더 (pure, host-test 대상).

- `building.yaml`       : 한 건물의 씬 구성(층 → exterior, 층 → env). → `SceneLibrary`(per-floor 해석).
- `collector.yaml`      : 런별 파라미터. `mode` + `common`/`teleop`/`auto`/`schedule` 4블록(소비
                          스코프별)을 평면 `CollectorRun` 으로 해석.
- `robot_interface.yaml`: 로봇별 ROS2 브리지 I/O 계약(구독 command + 발행 joint_states/cameras). → `RobotInterface`.

값 해석 규약 (exteriors/environments 의 각 항목):
  - **stem** (`hall_exterior`)        → `base_dir/<stem>.usda` → `.usd` 순으로 탐색.
  - **경로** (`/abs/x.usda`, `sub/x.usd`) → 절대면 그대로, 상대면 base_dir 기준.
  - **목록** (`[a, b, ...]`)           → 슬롯마다 random_gen.choice (랜덤; 단일은 결정적).
  base_dir: exteriors=lib_dir, environments=env_dir(미지정 시 lib_dir).

pxr 무관 — `yaml` 만 의존. PLAN_config_driven_collector.md §3/§4.
"""

from dataclasses import dataclass, field
import math
from leader_control import LeaderSpec, parse_leader_spec
from pathlib import Path
from typing import Optional

from scene_assembler import SceneLibrary
from randomization_config import RandomizationSpec, parse_randomization

USD_SUFFIXES = (".usda", ".usd")


@dataclass
class SpawnAxis:
    """스폰 축 1개(standoff/lateral/yaw) — 고정값 또는 [low, high, step] 랜덤 범위.

    yaml 스칼라 → 고정(low==high). yaml 리스트([low,high] | [low,high,step]) → 범위.
    sample(random_gen) 가 step 격자에 양자화된 값을 반환(step<=0 이면 연속 uniform).
    high==low 면 항상 low(고정) — 종전 스칼라 동작과 동일."""
    low: float
    high: float
    step: float = 0.0

    def __post_init__(self):
        values = (self.low, self.high, self.step)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"spawn 축 값은 모두 유한해야 합니다: {values}")
        if self.high < self.low:
            raise ValueError(f"spawn 축은 low<=high 이어야 합니다: {values}")
        if self.step < 0.0:
            raise ValueError(f"spawn step은 0 이상이어야 합니다: {self.step}")

    @property
    def is_random(self) -> bool:
        return self.high > self.low

    def sample(self, random_gen) -> float:
        if not self.is_random:
            return self.low
        if self.step and self.step > 0.0:
            # round()는 범위가 step으로 나누어떨어지지 않을 때 high를 넘는 격자를 만들 수 있다.
            step_count = int(math.floor((self.high - self.low) / self.step + 1e-12))
            return self.low + self.step * random_gen.randint(0, step_count)
        return random_gen.uniform(self.low, self.high)


@dataclass
class RobotSpawn:
    """common.robot.spawn — hall 버튼 앞 배치(이전 CLI --robot-standoff/--robot-yaw 흡수).
    각 축은 SpawnAxis(고정값 | [low,high,step] 랜덤 범위). 에피소드마다 sample 로 랜덤화 가능."""
    standoff: SpawnAxis                    # base 를 hall 버튼에서 띄울 거리(m, 법선 방향)
    lateral: SpawnAxis                     # 좌우 오프셋(m). 버튼 향하는 방향 기준 오른쪽 +, 왼쪽 -
    yaw: Optional[SpawnAxis] = None        # yaw(deg). None → hall 버튼 향하도록 자동


@dataclass
class MotionSpec:
    """auto.motion — cyclo_control AI-Worker MoveL 연동(런별 조정 param; auto 전용).

    frontier MoveIt(ee_pose_executor) 백엔드를 **대체**. cyclo movel 컨트롤러는 QP Cartesian 서보라
    plan/execute 완료 status가 없다. Isaac은 live base pose로 world goal을 base goal로 변환하고
    ``session/request/phase/base pose/duration``을 하나의 Float64MultiArray로 보낸다.
    relay는 같은 atomic payload에서 robotis_interfaces/MoveL을 발행하고 dispatch status를
    돌려준다. home만 기존 joint-space Int32 request를 유지한다. 도착 판정은 Isaac의 live
    articulation body pose에
    ``(ee_offset, ee_rotation_offset_wxyz)`` 고정변환을 합성한다(cyclo 는 도착 신호 없음).
    press 깊이는 여기 없음 — 샘플러(auto.press_sampling)가 ee_target 에 굽는다(이중화 금지).

    robot-identity 필드(arm_side/goal_frame/ee_link_prim/ee_offset/movel_topic)는 _parse_motion 이
    yaml 필수화한다(frontier 특정 기본값 silent fallback 금지 — robot-agnostic)."""
    # ── 접근 기하 (EE 프레임 축; 기하 기본값 — collector.yaml override) ──
    approach_axis: tuple = (0.0, 0.0, -1.0)  # EE 프레임 누름축(정면). end_effector_*_link 기준
    up_axis: tuple = (0.0, 1.0, 0.0)         # roll 고정 기준축(누름축과 ⟂). 샘플러가 버튼 수직축에 정렬
    roll_offset_deg: float = 0.0              # 접근축 기준 오른손 법칙 추가 roll(deg)
    retreat_strategy: str = "lowering"
    retreat_clearance: float = 0.07
    retreat_lowering: float = 0.25
    retreat_lowering_pos_tol: float = 0.01
    standoff_dist: float = 0.05              # 법선 반대로 pre-contact 거리(m) — approach 골 오프셋
    # ── robot-identity (parser 가 yaml 필수화; 기본값은 neutral placeholder) ──
    arm_side: str = "right"                  # right | left → movel_topic/EE 링크 좌우
    goal_frame: str = ""                     # ee_target TF parent = cyclo URDF base frame(예 base_link)
    ee_link_prim: str = ""                   # live articulation body 이름(예 arm_r_link7)
    ee_offset: tuple = (0.0, 0.0, 0.0)       # body → EE 고정 translation(body-local)
    ee_rotation_offset_wxyz: tuple = (1.0, 0.0, 0.0, 0.0)  # body → EE 고정회전(w,x,y,z)
    movel_topic: str = "/r_goal_move"        # cyclo MoveL 골 토픽(right=/r_goal_move, left=/l_goal_move)
    # ── 인터페이스 (right atomic command/status + 기존 bimanual home) ──
    command_protocol: str = "atomic_v1"
    right_command_topic: str = "/movel/right/command"
    right_status_topic: str = "/movel/right/status"
    dispatch_timeout_sec: float = 1.0
    ee_target_frame: str = "ee_target"       # 진단용 TF child(parent=goal_frame)
    home_signal_topic: str = "/movel/go_home"        # Int32 request-id → relay → bimanual home MoveJ
    home_joint_goal_topic: str = (
        "/ai_worker_movel_controller/bimanual_joint_goal"
    )
    home_joint_names: tuple = ()
    home_joint_positions: tuple = ()
    approach_duration_sec: float = 2.5       # collector가 atomic payload에 싣는 MoveL duration
    press_duration_sec: float = 1.0
    home_duration_sec: float = 3.0            # bimanual joint-space cubic reference duration
    # ── EE 수렴 판정(Isaac FK) 허용오차 ──
    reach_pos_tol: float = 0.01              # approach/press 도달 위치 허용(m)
    reach_ori_tol_deg: float = 5.0           # approach/press 도달 자세 허용(deg)
    home_pos_tol: float = 0.02               # home 복귀 위치 허용(m)
    home_ori_tol_deg: float = 8.0            # home 복귀 자세 허용(deg)


@dataclass
class LeftObservationSpec:
    """auto.left_observation — 랜덤 base 스폰 뒤 왼손목 카메라 재정렬 계약.

    시작 시 ``reference_*`` 고정 스폰에서 현재 검증된 왼팔 pose의
    ``button→camera`` 변환을 live PhysX로 계측한다. 실제 에피소드에서는 이 변환을
    목표 버튼에 다시 적용하고, ``body_name``의 MoveL 목표로 역산한 뒤 재잠금한다.
    """
    enabled: bool = True
    camera_name: str = "cam_left_wrist"
    body_name: str = "arm_l_link7"
    camera_offset: tuple = (0.105905168, 0.0, 0.007142259)
    camera_rotation_wxyz: tuple = (
        0.475435129, 0.475435129, 0.523413258, -0.523413258
    )
    # PhysX의 fixed-joint 병합 body → Cyclo URDF controlled-link 고정 SE(3).
    body_to_controlled_link_offset: tuple = (0.0, 0.0, -0.215)
    body_to_controlled_link_rotation_wxyz: tuple = (0.0, 1.0, 0.0, 0.0)
    # 양팔 home 시작 뒤 calibration 전에 도달할 Cyclo controlled-link pose(base_link 기준).
    reference_controlled_link_position: tuple = (0.358846, 0.203033, 1.078668)
    reference_controlled_link_rotation_wxyz: tuple = (
        0.387166, 0.671054, -0.385949, 0.500832
    )
    reference_standoff: float = 0.50
    reference_lateral: float = 0.0
    reference_yaw_deg: Optional[float] = None
    ee_target_frame: str = "left_observation_target"
    movel_topic: str = "/l_goal_move"
    align_signal_topic: str = "/movel/left_observation_align"
    lock_signal_topic: str = "/movel/left_observation_lock"
    align_status_topic: str = "/movel/left_observation_align_status"
    lock_status_topic: str = "/movel/left_observation_lock_status"
    lock_service: str = "/ai_worker_movel_controller/set_left_arm_lock"
    duration_sec: float = 2.5
    max_target_age: float = 0.5
    align_timeout_sec: float = 6.0
    lock_timeout_sec: float = 2.0
    reach_pos_tol: float = 0.01
    reach_ori_tol_deg: float = 5.0
    camera_angle_tol_deg: float = 6.0
    distance_tol: float = 0.02
    center_fraction: float = 0.50
    lock_settle_sec: float = 0.3
    max_joint_drift_rad: float = 0.01
    home_joint_tol_rad: float = 0.05


@dataclass
class HeadObservationSpec:
    """2축 head: press 전 버튼, 접수 후 표시기/홀 랜턴 단일 목표 관측."""
    enabled: bool = True
    camera_name: str = "cam_head"
    head1_body_name: str = "head_link1"
    head2_body_name: str = "head_link2"
    joint_names: tuple = ("head_joint1", "head_joint2")
    home_positions: tuple = (0.549, 0.0)
    joint_limits: tuple = ((-0.2317, 0.6951), (-0.35, 0.35))
    target: str = "auto"
    auto_priority: tuple = ("indicator", "hall_lantern")
    command_topic: str = "/movel/head_observation/command"
    status_topic: str = "/movel/head_observation/status"
    trajectory_topic: str = "/leader/joystick_controller_left/joint_trajectory"
    duration_sec: float = 1.0
    dispatch_timeout_sec: float = 1.0
    align_timeout_sec: float = 4.0
    settle_sec: float = 0.3
    joint_tolerance_rad: float = 0.02
    optical_angle_tolerance_deg: float = 6.0
    image_margin_ratio: float = 0.10
    required_when_present: bool = True


@dataclass
class UpperBodyHomeSpec:
    """auto.upper_body_home — 시작/종료에 측정값으로 검증할 canonical 19축."""
    joint_names: tuple
    joint_positions: tuple
    tolerance_rad: float = 0.05


@dataclass
class MobileRecordSpec:
    """common.robot.mobile — 이동 베이스의 관측/명령 3축 저장 계약.

    collector는 base 속도를 live articulation에서 읽고, command는 현재 실행
    경로가 실제로 소유한 값을 명시적으로 기록한다. 누락 값을 0으로 채우는
    fallback을 금지하기 위해 command는 YAML 필수값이다.
    """
    names: tuple
    command: tuple


@dataclass
class RobotSpec:
    """collector.yaml 의 `common.robot` 블록. 로봇 정의(cfg_module) + usd + 수집 대상(cameras/joints) + 배치(spawn).

    **robot-agnostic**: 로봇 ArticulationCfg·카메라 정의는 `cfg_module`(예: ffw_sg2_cfg.py)에서
    동적 로드한다 — mode_teleop/mode_auto 가 `cfg_symbol`(ArticulationCfg)을 복제해 usd/pos/yaw 만
    덮어쓰고, `camera_factory(prim_path)->{name:CameraCfg}` 로 카메라를 만든다. 다른 로봇은 같은 계약을
    따르는 자기 `*_cfg.py` 를 가리키면 됨(이 collector 코드는 특정 로봇 비의존).
    cfg_module/cfg_symbol 은 **필수**(frontier 기본값 제거 — silent frontier 로드 방지).
    cameras/joints 는 cfg_module 이 *정의*한 것 중 **이름으로 선택한 부분집합**(빈 목록이면 미수집)."""
    usd: str
    robot_type: str                       # converter embodiment 키(예: ffw_sg2)
    cameras: list                         # cfg_module 카메라 정의 이름 부분집합 (block '-' 목록)
    joints: list                          # 기록/관찰할 명시적 joint 이름 목록
    spawn: RobotSpawn
    mobile: Optional[MobileRecordSpec] = None
    cfg_module: str = ""                          # ArticulationCfg+카메라 정의 모듈 경로(.py) — 필수(parser 강제)
    cfg_symbol: str = ""                          # 모듈 내 ArticulationCfg 심볼명 — 필수(parser 강제)
    camera_factory: str = "build_camera_cfgs"     # 모듈 내 (prim_path)->{name:CameraCfg} 함수명(없으면 "")
    # NOTE: MoveL 연동(MotionSpec)은 auto 전용이라 RobotSpec 이 아니라 AutoSpec.motion 이 소유한다.


@dataclass
class RecordSpec:
    """collector.yaml 의 `common.record` 블록 — 에피소드 HDF5 수집 옵션 (T5, PLAN_data_collection.md).
    수집 on/off 는 `output_dir` 설정 여부로 결정(단일 스위치) — 별도 enabled 플래그 없음."""
    depth: bool = False        # depth 채널 저장 여부 (기본 off, 용량)
    hz: float = 15.0           # 캡처 주기(Hz) — 로봇 camera_factory·정책 추론 주기와 정합


@dataclass
class PressSampling:
    """auto.press_sampling — 누름 pose 샘플 범위. 깊이는 샘플러가 ee_target 에 굽는다(단일 owner).
    PLAN_auto_collection §3/§6."""
    approach_cone_deg: float = 15.0          # 법선 ±θ 접근 콘
    face_margin: float = 0.6                 # 버튼 면 대비 사용 비율(가장자리 여유)
    depth_ratio: tuple = (0.3, 0.6)          # (min,max) 검출임계~press_ceiling 사이 비율
    press_ceiling: float = 0.0017            # 샘플 깊이 상한(m) < 버튼 하드 스토퍼(2mm) — compliant 유지


@dataclass
class AutoSpec:
    """collector.yaml 의 `auto` 블록 — auto(무인) 모드 전용 파라미터. PLAN_auto_collection §6.

    `motion`(cyclo MoveL 연동)은 auto 만 소비하므로 여기에 둔다(teleop 은 motion=None 이어도
    무관). press_sampling/timeouts/save_failures 도 모두 auto 무인 루프 전용. home 도달 허용오차는
    EE 기반 판정으로 바뀌어 MotionSpec.home_pos_tol/home_ori_tol_deg 가 소유(구 home_tol_rad 제거)."""
    hall_direction: str = "up"
    spawn_anchor: str = "button"
    episodes: int = 20                       # 수집할 성공 에피소드 수
    post_press_delay_sec: float = 1.0        # 성공 press 후 retreat 완료→home 사이 정지(sim s)
    motion: Optional["MotionSpec"] = None    # cyclo MoveL 연동. mode=auto 필수
    left_observation: Optional["LeftObservationSpec"] = None
    head_observation: Optional["HeadObservationSpec"] = None
    upper_body_home: Optional["UpperBodyHomeSpec"] = None
    press_sampling: PressSampling = field(default_factory=PressSampling)
    approach_timeout_sec: float = 8.0        # APPROACH_WAIT(EE 수렴) 타임아웃 워치독
    press_timeout_sec: float = 8.0           # press 감지 타임아웃
    home_timeout_sec: float = 6.0            # home 복귀 타임아웃
    save_failures: bool = False              # 실패 에피소드도 저장(디버그)


@dataclass
class InferenceSpec:
    spawn_anchor: str = "button"


@dataclass
class CollectorRun:
    """collector.yaml 런 파라미터 (**평면 API**).

    yaml 은 최상위 `mode`/`randomization` + `common`/`teleop`/`auto`/`schedule`로 스코프를 나누지만,
    이 객체는 평면을 유지한다 — 파서(`load_collector`)가 중첩을 읽어 아래 평면 필드로 채운다.
    소비 코드(mode_*/러너)는 구조 변경과 무관하게 `run.seed`·`run.robot`·`run.max_stop_count` 등으로 접근.
      - `common`   → building_path/seed/max_stop_count/output_dir/record/robot
      - `auto`     → auto (AutoSpec; motion 포함)
      - `teleop.leader` → leader (실제 LG2 수신·모바일 주행)
      - `schedule` → episodes (run_multifloor.py trip 검증 전용; 수집 러너는 미사용)
    """
    building_path: str
    task_desc: str = "Press the elevator hall call button"
    episodes: int = 5                    # (schedule) run_multifloor.py trip 횟수. 수집 러너 미사용
    seed: int = 0
    max_stop_count: int = 2              # (common) 운행 중 끼울 중간 정차 상한(0=직통). interactive·run_multifloor 공용
    robot: Optional[RobotSpec] = None    # (common) 로봇 정의·배치. 없으면(또는 usd 없음) 수집 거부
    mode: str = "auto"                   # auto | teleop — common/teleop/auto 중 활성 모드 선택
    output_dir: Optional[str] = None     # (common) 수집 저장 경로(절대화됨). None → 수집 비활성
    record: RecordSpec = field(default_factory=RecordSpec)  # (common) 수집 옵션
    auto: Optional[AutoSpec] = None      # (auto) 무인 루프 파라미터. mode=auto 에서만 사용
    randomization: RandomizationSpec = field(default_factory=RandomizationSpec)
    inference: InferenceSpec = field(default_factory=InferenceSpec)
    leader: LeaderSpec = field(default_factory=LeaderSpec)

    @property
    def robot_usd(self) -> Optional[str]:
        """하위호환: 로봇 USD 경로(없으면 None). 신규 코드는 run.robot.usd 권장."""
        return self.robot.usd if self.robot else None


# ── robot_interface.yaml (Isaac OmniGraph ROS2 브리지 I/O 계약, robot-agnostic) ──
# collector.yaml(수집 런)과 분리된 와이어 계약 — teleop·VLA inference·TopicBasedSystem 가 공유.
# MotionSpec 이 이미 ROS2 토픽 인터페이스를 파싱하듯, 같은 모듈에서 로드(별도 파일 불필요).

@dataclass
class JointStatePublish:
    """observation.joint_states 한 항목 — splitter 출력 그룹 1개.

    Isaac ROS2PublishJointState 는 articulation 전체 DOF 를 joint_states_source 에 발행한다
    (5.1 노드가 subset 미지원). splitter(leader 컨테이너)가 source 에서 `joints` 를 **이름으로
    select + reorder** 해 `topic` 에 발행한다. leader 컨테이너는 cfg_module(isaaclab 의존) import 불가라
    그룹 키 참조 대신 **명시적 joint 이름 목록**을 둔다(robot_interface.yaml self-contained).
    순서는 학습 state modality 순서(예: omy_joint1..6)와 일치해야 함."""
    topic: str                          # splitter 발행 토픽 (예: /arm/joint_states; RobotClient 구독)
    joints: list                        # source 에서 뽑을 joint 이름(순서 = 학습 순서)
    rate_hz: float = 0.0                # 선택 throttle(<=0 = source 매 메시지 passthrough)


@dataclass
class CameraPublish:
    """observation.cameras 한 항목 — sim 카메라 → ROS2 토픽 매핑. name=cfg_module CAMERA_CONFIGS
    키(prim 출처), topic=RobotClient 구독 토픽. GR00T 모달리티명과 sim 키가 달라도(예: cam_top=cam_head)
    그 매핑은 (name, topic) 데이터로만 표현되고 코드엔 박지 않는다."""
    name: str                           # cfg_module CAMERA_CONFIGS 키
    topic: str                          # RobotClient 구독 토픽
    encoding: str = "compressed"        # compressed | raw
    transport_rotation_deg: int = 0


@dataclass
class FixedOdometry:
    topic: str = "/odom"
    frame_id: str = "world"
    child_frame_id: str = "base_link"


@dataclass
class RobotInterface:
    """robot_interface.yaml 전체 — ROS2 브리지 I/O 계약. 다른 로봇은 같은 스키마 자기 파일만 두면
    브리지 코드 무수정(robot-agnostic). PLAN_vla_inference_bridge.md §4."""
    prim_path: str                      # articulation.prim_path
    domain_id: int                      # transport.domain_id
    middleware: str                     # transport.middleware
    command_topic: str                  # action.command_topic (Isaac 구독, JointState)
    command_in_topics: list = field(default_factory=list)  # Cyclo JointTrajectory 입력(relay 병합)
    joint_states_source: str = ""       # Isaac ROS2PublishJointState 발행 토픽(전체 DOF). splitter 입력
    joint_states: list = field(default_factory=list)   # List[JointStatePublish] (splitter 출력 그룹들)
    cameras: list = field(default_factory=list)        # List[CameraPublish]
    odometry: Optional[FixedOdometry] = None


def _load_yaml(path: Path) -> dict:
    import yaml
    with open(path) as file_handle:
        return yaml.safe_load(file_handle) or {}


def _strict_bool(mapping: dict, key: str, default: bool, field_name: str) -> bool:
    """YAML boolean 필드. 문자열 ``"false"``를 bool("false")==True로 바꾸지 않는다."""
    if key not in mapping:
        return default
    value = mapping[key]
    if type(value) is not bool:
        raise ValueError(f"{field_name} 는 YAML boolean(true|false)이어야: {value!r}")
    return value


def _strict_int(value, field_name: str) -> int:
    """개수/seed/id 필드. bool·float·문자열의 암묵 변환/절삭을 금지한다."""
    if type(value) is not int:
        raise ValueError(f"{field_name} 는 정수여야: {value!r}")
    return value


def _parse_name_list(value) -> list:
    """robot.cameras / robot.joints 파싱.

    - block 목록(`- name` 여러 줄) → 이름 목록 그대로
    - 단일 스칼라 문자열 → [그 이름]
    - `~`/null/`none`/빈값 → [] (미수집)
    그룹 단축(arm 등) 미지원 — 명시적 이름만 (호출측이 frontier_cfg 로 검증)."""
    if value is None:
        return []
    if isinstance(value, str):
        if value.strip().lower() in ("none", "~", ""):
            return []
        return [value]
    return [str(item) for item in value]


def _parse_record(record_data) -> RecordSpec:
    """`record` 블록 → RecordSpec. 블록 없으면 기본값(depth False/hz 10).
    수집 on/off 는 output_dir 로 결정 — record.enabled 는 더 이상 없음(있어도 무시)."""
    if not record_data:
        return RecordSpec()
    record = RecordSpec(
        depth=_strict_bool(record_data, "depth", False, "common.record.depth"),
        hz=float(record_data.get("hz", 10.0)),
    )
    if not math.isfinite(record.hz) or record.hz <= 0.0:
        raise ValueError(f"common.record.hz 는 유한한 양수여야: {record.hz}")
    if not record.hz.is_integer():
        raise ValueError(f"common.record.hz 는 데이터 계약상 정수 Hz여야: {record.hz}")
    return record


def _parse_spawn_axis(value, default: Optional["SpawnAxis"]) -> Optional["SpawnAxis"]:
    """스폰 축 1개 파싱. 스칼라 → 고정 SpawnAxis(v,v,0). [low,high]|[low,high,step] → 범위.
    None(키 부재/`~`) → default(standoff/lateral 는 고정 기본, yaw 는 None=auto)."""
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        items = [float(item) for item in value]
        if len(items) == 2:
            first, second, step = items[0], items[1], 0.0
        elif len(items) == 3:
            first, second, step = items
        else:
            raise ValueError(f"spawn 축은 [low,high] 또는 [low,high,step]: {value}")
        # 두 끝점은 순서 무관 — min/max 로 정규화(음수 범위에서 [-85,-97] 처럼 역순 기입 허용).
        low, high = min(first, second), max(first, second)
        if step < 0.0:                                   # step 은 격자 간격(부호 무의미) → abs 로 허용
            step = -step
        return SpawnAxis(low, high, step)
    fixed = float(value)
    return SpawnAxis(fixed, fixed, 0.0)


def _parse_robot(robot_data) -> Optional["RobotSpec"]:
    """`robot` 블록 → RobotSpec. 블록 부재 또는 usd 없으면 None(수집 거부). cfg_module/cfg_symbol 은
    **필수**(frontier 기본값 제거 — robot-agnostic, silent frontier 로드 방지). legacy 평면
    `robot_usd` 키 fallback 은 폐지."""
    if not robot_data:
        return None
    usd = robot_data.get("usd")
    if not usd:
        return None
    for required_key in ("robot_type", "cfg_module", "cfg_symbol"):
        if not str(robot_data.get(required_key, "")).strip():
            raise ValueError(f"common.robot.{required_key} 필수(robot-agnostic — frontier 기본값 없음)")
    spawn_data = robot_data.get("spawn") or {}
    cameras = _parse_name_list(robot_data.get("cameras"))
    joints = _parse_name_list(robot_data.get("joints"))
    if any(not name.strip() for name in cameras):
        raise ValueError(f"common.robot.cameras에 빈 이름이 있습니다: {cameras}")
    if any(not name.strip() for name in joints):
        raise ValueError(f"common.robot.joints에 빈 이름이 있습니다: {joints}")
    if len(cameras) != len(set(cameras)):
        raise ValueError(f"common.robot.cameras 중복: {cameras}")
    if len(joints) != len(set(joints)):
        raise ValueError(f"common.robot.joints 중복: {joints}")
    mobile_data = robot_data.get("mobile")
    mobile = None
    if mobile_data is not None:
        if not isinstance(mobile_data, dict):
            raise ValueError("common.robot.mobile은 mapping이어야 합니다")
        names = tuple(_parse_name_list(mobile_data.get("names")))
        expected_names = ("linear_x", "linear_y", "angular_z")
        if names != expected_names:
            raise ValueError(
                "common.robot.mobile.names는 base-frame 3축 순서와 정확히 "
                f"일치해야 합니다: 기대={expected_names}, 입력={names}"
            )
        if "command" not in mobile_data:
            raise ValueError(
                "common.robot.mobile.command 필수 — 누락 command의 zero padding 금지"
            )
        command = _parse_float_tuple(mobile_data.get("command"), 3, ())
        mobile = MobileRecordSpec(names=names, command=command)
    standoff = _parse_spawn_axis(
        spawn_data.get("standoff"), SpawnAxis(0.7, 0.7, 0.0)
    )
    lateral = _parse_spawn_axis(
        spawn_data.get("lateral"), SpawnAxis(0.0, 0.0, 0.0)
    )
    yaw = _parse_spawn_axis(spawn_data.get("yaw"), None)
    if standoff.low <= 0.0:
        raise ValueError(
            f"common.robot.spawn.standoff는 전 범위에서 양수여야 합니다: "
            f"[{standoff.low}, {standoff.high}]"
        )
    return RobotSpec(
        usd=str(usd),
        robot_type=str(robot_data["robot_type"]).strip(),
        cameras=cameras,
        joints=joints,
        spawn=RobotSpawn(
            standoff=standoff,
            lateral=lateral,
            yaw=yaw,
        ),
        mobile=mobile,
        cfg_module=str(robot_data["cfg_module"]).strip(),
        cfg_symbol=str(robot_data["cfg_symbol"]).strip(),
        camera_factory=str(robot_data.get("camera_factory", "build_camera_cfgs")).strip(),
    )


def _parse_float_tuple(value, length: int, default: tuple) -> tuple:
    """yaml 목록 → float 튜플(길이 검증). None → default."""
    if value is None:
        return default
    items = [float(item) for item in value]
    if len(items) != length:
        raise ValueError(f"길이 {length} 기대, {len(items)} 받음: {value}")
    if not all(math.isfinite(item) for item in items):
        raise ValueError(f"모든 값은 유한해야 함: {value}")
    return tuple(items)


def _parse_motion(motion_data) -> Optional["MotionSpec"]:
    """`auto.motion` 블록 → MotionSpec(cyclo MoveL 연동). 블록 부재 시 None(teleop 불필요).
    robot-identity 키(arm_side/goal_frame/ee_link_prim/ee_offset/movel_topic)는 **필수** —
    없으면 fail-fast(frontier 기본값 silent fallback 방지). 나머지는 부분 지정 시 기본값."""
    if not motion_data:
        return None
    defaults = MotionSpec()
    legacy_keys = {
        "approach_signal_topic",
        "press_signal_topic",
    }
    configured_legacy_keys = sorted(legacy_keys.intersection(motion_data))
    if configured_legacy_keys:
        raise ValueError(
            "auto.motion legacy 분리 command topic은 atomic_v1과 함께 사용할 수 "
            f"없습니다: {configured_legacy_keys}"
        )
    for required_key in ("arm_side", "goal_frame", "ee_link_prim", "ee_offset", "movel_topic"):
        if required_key == "ee_offset":
            missing = motion_data.get(required_key) is None
        else:
            missing = not str(motion_data.get(required_key, "")).strip()
        if missing:
            raise ValueError(f"auto.motion.{required_key} 필수(robot-identity — 기본값 없음)")
    arm_side = str(motion_data["arm_side"]).strip().lower()
    if arm_side not in ("right", "left"):
        raise ValueError(f"auto.motion.arm_side 는 right|left 여야: '{arm_side}'")
    home_joint_names_raw = motion_data.get("home_joint_names")
    home_joint_positions_raw = motion_data.get("home_joint_positions")
    if not isinstance(home_joint_names_raw, (list, tuple)):
        raise ValueError(
            "auto.motion.home_joint_names 는 양팔 14축 이름 목록이어야"
        )
    if not isinstance(home_joint_positions_raw, (list, tuple)):
        raise ValueError(
            "auto.motion.home_joint_positions 는 양팔 14축 위치 목록이어야"
        )
    home_joint_names = tuple(
        str(joint_name).strip() for joint_name in home_joint_names_raw
    )
    try:
        home_joint_positions = tuple(
            float(position) for position in home_joint_positions_raw
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "auto.motion.home_joint_positions 는 숫자 목록이어야"
        ) from error
    if len(home_joint_names) != 14:
        raise ValueError(
            "auto.motion.home_joint_names 는 양팔 14축이어야: "
            f"{len(home_joint_names)}"
        )
    if len(home_joint_positions) != len(home_joint_names):
        raise ValueError(
            "auto.motion home joint 이름/위치 길이는 같아야 함: "
            f"{len(home_joint_names)}/{len(home_joint_positions)}"
        )
    if any(not joint_name for joint_name in home_joint_names):
        raise ValueError("auto.motion.home_joint_names 에 빈 이름이 있습니다")
    if len(set(home_joint_names)) != len(home_joint_names):
        raise ValueError(
            "auto.motion.home_joint_names 는 중복될 수 없음: "
            f"{home_joint_names}"
        )
    expected_home_joint_names = {
        f"arm_{side}_joint{index}"
        for side in ("l", "r")
        for index in range(1, 8)
    }
    if set(home_joint_names) != expected_home_joint_names:
        missing = sorted(expected_home_joint_names - set(home_joint_names))
        extra = sorted(set(home_joint_names) - expected_home_joint_names)
        raise ValueError(
            "auto.motion.home_joint_names 는 FFW 양팔 14축과 정확히 일치해야: "
            f"missing={missing} extra={extra}"
        )
    if not all(math.isfinite(position) for position in home_joint_positions):
        raise ValueError(
            "auto.motion.home_joint_positions 는 모두 유한해야: "
            f"{home_joint_positions}"
        )
    spec = MotionSpec(
        approach_axis=_parse_float_tuple(motion_data.get("approach_axis"), 3, defaults.approach_axis),
        up_axis=_parse_float_tuple(motion_data.get("up_axis"), 3, defaults.up_axis),
        roll_offset_deg=float(motion_data.get("roll_offset_deg", defaults.roll_offset_deg)),
        retreat_strategy=str(motion_data.get("retreat_strategy", defaults.retreat_strategy)),
        retreat_clearance=float(motion_data.get("retreat_clearance", defaults.retreat_clearance)),
        retreat_lowering=float(motion_data.get("retreat_lowering", defaults.retreat_lowering)),
        retreat_lowering_pos_tol=float(motion_data.get("retreat_lowering_pos_tol", defaults.retreat_lowering_pos_tol)),
        standoff_dist=float(motion_data.get("standoff_dist", defaults.standoff_dist)),
        arm_side=arm_side,
        goal_frame=str(motion_data["goal_frame"]).strip(),
        ee_link_prim=str(motion_data["ee_link_prim"]).strip(),
        ee_offset=_parse_float_tuple(motion_data.get("ee_offset"), 3, defaults.ee_offset),
        ee_rotation_offset_wxyz=_parse_float_tuple(
            motion_data.get("ee_rotation_offset_wxyz"),
            4,
            defaults.ee_rotation_offset_wxyz,
        ),
        movel_topic=str(motion_data["movel_topic"]).strip(),
        command_protocol=str(
            motion_data.get("command_protocol", defaults.command_protocol)
        ).strip(),
        right_command_topic=str(
            motion_data.get(
                "right_command_topic", defaults.right_command_topic
            )
        ).strip(),
        right_status_topic=str(
            motion_data.get("right_status_topic", defaults.right_status_topic)
        ).strip(),
        dispatch_timeout_sec=float(
            motion_data.get(
                "dispatch_timeout_sec", defaults.dispatch_timeout_sec
            )
        ),
        ee_target_frame=str(
            motion_data.get("ee_target_frame", defaults.ee_target_frame)
        ).strip(),
        home_signal_topic=str(
            motion_data.get("home_signal_topic", defaults.home_signal_topic)
        ).strip(),
        home_joint_goal_topic=str(
            motion_data.get(
                "home_joint_goal_topic", defaults.home_joint_goal_topic
            )
        ).strip(),
        home_joint_names=home_joint_names,
        home_joint_positions=home_joint_positions,
        approach_duration_sec=float(motion_data.get("approach_duration_sec", defaults.approach_duration_sec)),
        press_duration_sec=float(motion_data.get("press_duration_sec", defaults.press_duration_sec)),
        home_duration_sec=float(motion_data.get("home_duration_sec", defaults.home_duration_sec)),
        reach_pos_tol=float(motion_data.get("reach_pos_tol", defaults.reach_pos_tol)),
        reach_ori_tol_deg=float(motion_data.get("reach_ori_tol_deg", defaults.reach_ori_tol_deg)),
        home_pos_tol=float(motion_data.get("home_pos_tol", defaults.home_pos_tol)),
        home_ori_tol_deg=float(motion_data.get("home_ori_tol_deg", defaults.home_ori_tol_deg)),
    )
    positive_fields = {
        "standoff_dist": spec.standoff_dist,
        "dispatch_timeout_sec": spec.dispatch_timeout_sec,
        "approach_duration_sec": spec.approach_duration_sec,
        "press_duration_sec": spec.press_duration_sec,
        "home_duration_sec": spec.home_duration_sec,
        "reach_pos_tol": spec.reach_pos_tol,
        "reach_ori_tol_deg": spec.reach_ori_tol_deg,
        "home_pos_tol": spec.home_pos_tol,
        "home_ori_tol_deg": spec.home_ori_tol_deg,
    }
    for field_name, value in positive_fields.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"auto.motion.{field_name} 는 유한한 양수여야: {value}")
    if not math.isfinite(spec.roll_offset_deg):
        raise ValueError(
            f"auto.motion.roll_offset_deg 는 유한해야: {spec.roll_offset_deg}"
        )
    approach_norm = math.sqrt(sum(value * value for value in spec.approach_axis))
    up_norm = math.sqrt(sum(value * value for value in spec.up_axis))
    if approach_norm < 1e-9 or up_norm < 1e-9:
        raise ValueError("auto.motion.approach_axis/up_axis 는 영벡터일 수 없음")
    cosine = sum(a * b for a, b in zip(spec.approach_axis, spec.up_axis)) / (approach_norm * up_norm)
    if abs(cosine) > 1.0 - 1e-6:
        raise ValueError("auto.motion.approach_axis 와 up_axis 는 평행할 수 없음")
    ee_rotation_norm = math.sqrt(
        sum(value * value for value in spec.ee_rotation_offset_wxyz)
    )
    if not math.isclose(ee_rotation_norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            "auto.motion.ee_rotation_offset_wxyz 는 단위 quaternion이어야: "
            f"{spec.ee_rotation_offset_wxyz} (norm={ee_rotation_norm})"
        )
    if spec.command_protocol != "atomic_v1":
        raise ValueError(
            "auto.motion.command_protocol은 atomic_v1이어야 합니다: "
            f"{spec.command_protocol!r}"
        )
    transport_topics = [
        spec.right_command_topic,
        spec.right_status_topic,
        spec.home_signal_topic,
    ]
    command_topics = [
        spec.movel_topic,
        spec.home_joint_goal_topic,
        *transport_topics,
    ]
    if any(not topic.strip() for topic in command_topics):
        raise ValueError("auto.motion command/status 토픽은 비어 있을 수 없음")
    if len(command_topics) != len(set(command_topics)):
        raise ValueError(
            "auto.motion command/status/MoveL/MoveJ 토픽은 서로 달라야: "
            f"{command_topics}"
        )
    return spec


def _parse_left_observation(observation_data) -> Optional["LeftObservationSpec"]:
    """`auto.left_observation` 블록 → LeftObservationSpec. 블록 부재 시 기존 정적 왼팔 동작."""
    if not observation_data:
        return None
    defaults = LeftObservationSpec()
    reference = observation_data.get("reference_spawn") or {}
    reference_link_pose = (
        observation_data.get("reference_controlled_link_pose") or {}
    )
    reference_yaw = reference.get("yaw", defaults.reference_yaw_deg)
    if reference_yaw is not None:
        reference_yaw = float(reference_yaw)
    spec = LeftObservationSpec(
        enabled=_strict_bool(
            observation_data, "enabled", defaults.enabled, "auto.left_observation.enabled"
        ),
        camera_name=str(
            observation_data.get("camera_name", defaults.camera_name)
        ).strip(),
        body_name=str(observation_data.get("body_name", defaults.body_name)).strip(),
        camera_offset=_parse_float_tuple(
            observation_data.get("camera_offset"), 3, defaults.camera_offset
        ),
        camera_rotation_wxyz=_parse_float_tuple(
            observation_data.get("camera_rotation_wxyz"),
            4,
            defaults.camera_rotation_wxyz,
        ),
        body_to_controlled_link_offset=_parse_float_tuple(
            observation_data.get("body_to_controlled_link_offset"),
            3,
            defaults.body_to_controlled_link_offset,
        ),
        body_to_controlled_link_rotation_wxyz=_parse_float_tuple(
            observation_data.get("body_to_controlled_link_rotation_wxyz"),
            4,
            defaults.body_to_controlled_link_rotation_wxyz,
        ),
        reference_controlled_link_position=_parse_float_tuple(
            reference_link_pose.get("position"),
            3,
            defaults.reference_controlled_link_position,
        ),
        reference_controlled_link_rotation_wxyz=_parse_float_tuple(
            reference_link_pose.get("orientation_wxyz"),
            4,
            defaults.reference_controlled_link_rotation_wxyz,
        ),
        reference_standoff=float(
            reference.get("standoff", defaults.reference_standoff)
        ),
        reference_lateral=float(
            reference.get("lateral", defaults.reference_lateral)
        ),
        reference_yaw_deg=reference_yaw,
        ee_target_frame=str(
            observation_data.get("ee_target_frame", defaults.ee_target_frame)
        ).strip(),
        movel_topic=str(
            observation_data.get("movel_topic", defaults.movel_topic)
        ).strip(),
        align_signal_topic=str(
            observation_data.get("align_signal_topic", defaults.align_signal_topic)
        ).strip(),
        lock_signal_topic=str(
            observation_data.get("lock_signal_topic", defaults.lock_signal_topic)
        ).strip(),
        align_status_topic=str(
            observation_data.get("align_status_topic", defaults.align_status_topic)
        ).strip(),
        lock_status_topic=str(
            observation_data.get("lock_status_topic", defaults.lock_status_topic)
        ).strip(),
        lock_service=str(
            observation_data.get("lock_service", defaults.lock_service)
        ).strip(),
        duration_sec=float(
            observation_data.get("duration_sec", defaults.duration_sec)
        ),
        max_target_age=float(
            observation_data.get("max_target_age", defaults.max_target_age)
        ),
        align_timeout_sec=float(
            observation_data.get("align_timeout_sec", defaults.align_timeout_sec)
        ),
        lock_timeout_sec=float(
            observation_data.get("lock_timeout_sec", defaults.lock_timeout_sec)
        ),
        reach_pos_tol=float(
            observation_data.get("reach_pos_tol", defaults.reach_pos_tol)
        ),
        reach_ori_tol_deg=float(
            observation_data.get("reach_ori_tol_deg", defaults.reach_ori_tol_deg)
        ),
        camera_angle_tol_deg=float(
            observation_data.get(
                "camera_angle_tol_deg", defaults.camera_angle_tol_deg
            )
        ),
        distance_tol=float(
            observation_data.get("distance_tol", defaults.distance_tol)
        ),
        center_fraction=float(
            observation_data.get("center_fraction", defaults.center_fraction)
        ),
        lock_settle_sec=float(
            observation_data.get("lock_settle_sec", defaults.lock_settle_sec)
        ),
        max_joint_drift_rad=float(
            observation_data.get("max_joint_drift_rad", defaults.max_joint_drift_rad)
        ),
        home_joint_tol_rad=float(
            observation_data.get(
                "home_joint_tol_rad", defaults.home_joint_tol_rad
            )
        ),
    )
    if not spec.enabled:
        return spec
    names = {
        "camera_name": spec.camera_name,
        "body_name": spec.body_name,
        "ee_target_frame": spec.ee_target_frame,
        "movel_topic": spec.movel_topic,
        "align_signal_topic": spec.align_signal_topic,
        "lock_signal_topic": spec.lock_signal_topic,
        "align_status_topic": spec.align_status_topic,
        "lock_status_topic": spec.lock_status_topic,
        "lock_service": spec.lock_service,
    }
    empty_names = [name for name, value in names.items() if not value]
    if empty_names:
        raise ValueError(f"auto.left_observation 이름/토픽은 비어 있을 수 없음: {empty_names}")
    topics = [
        spec.movel_topic,
        spec.align_signal_topic,
        spec.lock_signal_topic,
        spec.align_status_topic,
        spec.lock_status_topic,
    ]
    if len(topics) != len(set(topics)):
        raise ValueError(f"auto.left_observation 토픽은 서로 달라야: {topics}")
    positive_fields = {
        "reference_spawn.standoff": spec.reference_standoff,
        "duration_sec": spec.duration_sec,
        "max_target_age": spec.max_target_age,
        "align_timeout_sec": spec.align_timeout_sec,
        "lock_timeout_sec": spec.lock_timeout_sec,
        "reach_pos_tol": spec.reach_pos_tol,
        "reach_ori_tol_deg": spec.reach_ori_tol_deg,
        "camera_angle_tol_deg": spec.camera_angle_tol_deg,
        "distance_tol": spec.distance_tol,
        "lock_settle_sec": spec.lock_settle_sec,
        "max_joint_drift_rad": spec.max_joint_drift_rad,
        "home_joint_tol_rad": spec.home_joint_tol_rad,
    }
    for field_name, value in positive_fields.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"auto.left_observation.{field_name} 는 유한한 양수여야: {value}"
            )
    if spec.camera_angle_tol_deg > 180.0:
        raise ValueError(
            "auto.left_observation.camera_angle_tol_deg 는 180 이하여야: "
            f"{spec.camera_angle_tol_deg}"
        )
    finite_fields = {
        "reference_spawn.lateral": spec.reference_lateral,
        "reference_spawn.yaw": spec.reference_yaw_deg,
    }
    for field_name, value in finite_fields.items():
        if value is not None and not math.isfinite(value):
            raise ValueError(
                f"auto.left_observation.{field_name} 는 유한해야: {value}"
            )
    if not (0.0 < spec.center_fraction <= 1.0):
        raise ValueError(
            "auto.left_observation.center_fraction 은 0<값<=1 이어야: "
            f"{spec.center_fraction}"
        )
    rotations = {
        "camera_rotation_wxyz": spec.camera_rotation_wxyz,
        "body_to_controlled_link_rotation_wxyz":
            spec.body_to_controlled_link_rotation_wxyz,
        "reference_controlled_link_pose.orientation_wxyz":
            spec.reference_controlled_link_rotation_wxyz,
    }
    for field_name, quaternion in rotations.items():
        rotation_norm = math.sqrt(sum(value * value for value in quaternion))
        if not math.isclose(rotation_norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"auto.left_observation.{field_name} 는 단위 quaternion이어야: "
                f"{quaternion} (norm={rotation_norm})"
            )
    return spec


def _parse_head_observation(observation_data) -> Optional["HeadObservationSpec"]:
    """Parse button-first and post-press single-result head gaze settings."""
    if not observation_data:
        return None
    defaults = HeadObservationSpec()
    legacy_keys = {"joint_value_topics", "signal_topic"}
    configured_legacy_keys = sorted(legacy_keys.intersection(observation_data))
    if configured_legacy_keys:
        raise ValueError(
            "auto.head_observation legacy scalar/request topic은 atomic command와 "
            f"함께 사용할 수 없습니다: {configured_legacy_keys}"
        )
    joint_names = tuple(
        _parse_name_list(observation_data.get("joint_names", defaults.joint_names))
    )
    home_positions = _parse_float_tuple(
        observation_data.get("home_positions"), 2, defaults.home_positions
    )
    limits_raw = observation_data.get("joint_limits", defaults.joint_limits)
    if not isinstance(limits_raw, (list, tuple)) or len(limits_raw) != 2:
        raise ValueError(
            "auto.head_observation.joint_limits는 [[low,high], ...] 2축이어야"
        )
    joint_limits = tuple(
        _parse_float_tuple(limit, 2, ()) for limit in limits_raw
    )
    priority = tuple(
        _parse_name_list(
            observation_data.get("auto_priority", defaults.auto_priority)
        )
    )
    spec = HeadObservationSpec(
        enabled=_strict_bool(
            observation_data,
            "enabled",
            defaults.enabled,
            "auto.head_observation.enabled",
        ),
        camera_name=str(
            observation_data.get("camera_name", defaults.camera_name)
        ).strip(),
        head1_body_name=str(
            observation_data.get("head1_body_name", defaults.head1_body_name)
        ).strip(),
        head2_body_name=str(
            observation_data.get("head2_body_name", defaults.head2_body_name)
        ).strip(),
        joint_names=joint_names,
        home_positions=home_positions,
        joint_limits=joint_limits,
        target=str(observation_data.get("target", defaults.target)).strip(),
        auto_priority=priority,
        command_topic=str(
            observation_data.get("command_topic", defaults.command_topic)
        ).strip(),
        status_topic=str(
            observation_data.get("status_topic", defaults.status_topic)
        ).strip(),
        trajectory_topic=str(
            observation_data.get(
                "trajectory_topic", defaults.trajectory_topic
            )
        ).strip(),
        duration_sec=float(
            observation_data.get("duration_sec", defaults.duration_sec)
        ),
        dispatch_timeout_sec=float(
            observation_data.get(
                "dispatch_timeout_sec", defaults.dispatch_timeout_sec
            )
        ),
        align_timeout_sec=float(
            observation_data.get(
                "align_timeout_sec", defaults.align_timeout_sec
            )
        ),
        settle_sec=float(
            observation_data.get("settle_sec", defaults.settle_sec)
        ),
        joint_tolerance_rad=float(
            observation_data.get(
                "joint_tolerance_rad", defaults.joint_tolerance_rad
            )
        ),
        optical_angle_tolerance_deg=float(
            observation_data.get(
                "optical_angle_tolerance_deg",
                defaults.optical_angle_tolerance_deg,
            )
        ),
        image_margin_ratio=float(
            observation_data.get(
                "image_margin_ratio", defaults.image_margin_ratio
            )
        ),
        required_when_present=_strict_bool(
            observation_data,
            "required_when_present",
            defaults.required_when_present,
            "auto.head_observation.required_when_present",
        ),
    )
    if not spec.enabled:
        return spec
    if spec.joint_names != ("head_joint1", "head_joint2"):
        raise ValueError(
            "auto.head_observation.joint_names 순서는 "
            "['head_joint1','head_joint2']여야"
        )
    if spec.target not in ("auto", "indicator", "hall_lantern"):
        raise ValueError(
            "auto.head_observation.target(press 후 결과 목표)은 "
            "auto|indicator|hall_lantern이어야: "
            f"{spec.target}"
        )
    if spec.auto_priority != ("indicator", "hall_lantern"):
        raise ValueError(
            "auto.head_observation.auto_priority는 "
            "['indicator','hall_lantern']이어야"
        )
    names = (
        spec.camera_name,
        spec.head1_body_name,
        spec.head2_body_name,
        *spec.joint_names,
        spec.command_topic,
        spec.status_topic,
        spec.trajectory_topic,
    )
    if any(not name for name in names):
        raise ValueError("auto.head_observation 이름/토픽은 비어 있을 수 없습니다")
    topics = (
        spec.command_topic,
        spec.status_topic,
        spec.trajectory_topic,
    )
    if len(topics) != len(set(topics)):
        raise ValueError(
            f"auto.head_observation 토픽은 서로 달라야 합니다: {topics}"
        )
    for index, (low, high) in enumerate(spec.joint_limits):
        if high <= low:
            raise ValueError(
                f"auto.head_observation.joint_limits[{index}] low<high여야"
            )
        if not low <= spec.home_positions[index] <= high:
            raise ValueError(
                "auto.head_observation.home_positions가 joint limit 밖입니다: "
                f"joint={spec.joint_names[index]} home={spec.home_positions[index]} "
                f"limit=({low},{high})"
            )
    positive_fields = {
        "duration_sec": spec.duration_sec,
        "dispatch_timeout_sec": spec.dispatch_timeout_sec,
        "align_timeout_sec": spec.align_timeout_sec,
        "settle_sec": spec.settle_sec,
        "joint_tolerance_rad": spec.joint_tolerance_rad,
        "optical_angle_tolerance_deg": spec.optical_angle_tolerance_deg,
    }
    for field_name, value in positive_fields.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"auto.head_observation.{field_name}는 유한한 양수여야: {value}"
            )
    if not (0.0 <= spec.image_margin_ratio < 0.5):
        raise ValueError(
            "auto.head_observation.image_margin_ratio는 0<=값<0.5여야: "
            f"{spec.image_margin_ratio}"
        )
    return spec


def _parse_upper_body_home(home_data) -> Optional["UpperBodyHomeSpec"]:
    """Parse and validate the explicit Cyclo canonical upper-body19 home."""
    if not home_data:
        return None
    joint_names = tuple(_parse_name_list(home_data.get("joint_names")))
    expected_names = tuple(
        [f"arm_l_joint{index}" for index in range(1, 8)]
        + ["gripper_l_joint1"]
        + [f"arm_r_joint{index}" for index in range(1, 8)]
        + ["gripper_r_joint1", "head_joint1", "head_joint2", "lift_joint"]
    )
    if joint_names != expected_names:
        raise ValueError(
            "auto.upper_body_home.joint_names는 canonical 19축 순서와 "
            f"일치해야: 기대={expected_names}, 입력={joint_names}"
        )
    positions_raw = home_data.get("joint_positions")
    if not isinstance(positions_raw, (list, tuple)):
        raise ValueError(
            "auto.upper_body_home.joint_positions는 19축 목록이어야"
        )
    positions = _parse_float_tuple(positions_raw, 19, ())
    tolerance = float(home_data.get("tolerance_rad", 0.05))
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(
            "auto.upper_body_home.tolerance_rad는 유한한 양수여야: "
            f"{tolerance}"
        )
    return UpperBodyHomeSpec(
        joint_names=joint_names,
        joint_positions=positions,
        tolerance_rad=tolerance,
    )


# 버튼 하드 스토퍼(누름 joint LowerLimit). press_ceiling 은 이보다 작아야 compliant 구간 유지.
# (button cfg 의 press_depth = elevator.yaml; 여기선 안전검증용 상수로만 참조.)
_BUTTON_HARD_STOP_M = 0.002


def _parse_press_sampling(ps_data) -> PressSampling:
    """`auto.press_sampling` → PressSampling. depth_ratio/press_ceiling 정합 검증."""
    defaults = PressSampling()
    if not ps_data:
        return defaults
    depth_ratio = _parse_float_tuple(ps_data.get("depth_ratio"), 2, defaults.depth_ratio)
    ratio_min, ratio_max = depth_ratio
    if not (0.0 <= ratio_min <= ratio_max <= 1.0):
        raise ValueError(f"depth_ratio 는 0<=min<=max<=1 이어야: {depth_ratio}")
    press_ceiling = float(ps_data.get("press_ceiling", defaults.press_ceiling))
    if not math.isfinite(press_ceiling) or press_ceiling <= 0.0:
        raise ValueError(f"press_ceiling 양수여야: {press_ceiling}")
    if press_ceiling >= _BUTTON_HARD_STOP_M:
        raise ValueError(
            f"press_ceiling({press_ceiling}m) 은 버튼 하드 스토퍼"
            f"({_BUTTON_HARD_STOP_M}m)보다 작아야 함"
        )
    approach_cone_deg = float(ps_data.get("approach_cone_deg", defaults.approach_cone_deg))
    face_margin = float(ps_data.get("face_margin", defaults.face_margin))
    if not (0.0 <= approach_cone_deg < 90.0):
        raise ValueError(f"approach_cone_deg 는 0<=값<90 이어야: {approach_cone_deg}")
    if not (0.0 < face_margin <= 1.0):
        raise ValueError(f"face_margin 은 0<값<=1 이어야: {face_margin}")
    return PressSampling(
        approach_cone_deg=approach_cone_deg,
        face_margin=face_margin,
        depth_ratio=depth_ratio,
        press_ceiling=press_ceiling,
    )


def _parse_auto(auto_data) -> Optional[AutoSpec]:
    """`auto` 블록 → AutoSpec. 블록 부재 시 None(mode!=auto 면 미사용). timeouts 는 중첩 dict.
    `motion`(MoveIt executor 연동)도 여기서 파싱한다(auto 전용; 부재 시 None → mode_auto 가 거부)."""
    if not auto_data:
        return None
    defaults = AutoSpec()
    timeouts = auto_data.get("timeouts") or {}
    spec = AutoSpec(
        hall_direction=str(auto_data.get("hall_direction", "up")),
        spawn_anchor=str(auto_data.get("spawn_anchor", "button")),
        episodes=_strict_int(
            auto_data.get("episodes", defaults.episodes), "auto.episodes"
        ),
        post_press_delay_sec=float(
            auto_data.get(
                "post_press_delay_sec", defaults.post_press_delay_sec
            )
        ),
        motion=_parse_motion(auto_data.get("motion")),
        left_observation=_parse_left_observation(auto_data.get("left_observation")),
        head_observation=_parse_head_observation(auto_data.get("head_observation")),
        upper_body_home=_parse_upper_body_home(auto_data.get("upper_body_home")),
        press_sampling=_parse_press_sampling(auto_data.get("press_sampling")),
        approach_timeout_sec=float(timeouts.get("approach_sec", defaults.approach_timeout_sec)),
        press_timeout_sec=float(timeouts.get("press_sec", defaults.press_timeout_sec)),
        home_timeout_sec=float(timeouts.get("home_sec", defaults.home_timeout_sec)),
        save_failures=_strict_bool(
            auto_data, "save_failures", defaults.save_failures, "auto.save_failures"
        ),
    )
    if spec.hall_direction not in ("up", "down"):
        raise ValueError("auto.hall_direction must be up/down")
    if spec.spawn_anchor not in ("button", "panel"):
        raise ValueError("auto.spawn_anchor must be button/panel")
    if spec.episodes <= 0:
        raise ValueError(f"auto.episodes 는 양수여야: {spec.episodes}")
    if (
        not math.isfinite(spec.post_press_delay_sec)
        or spec.post_press_delay_sec < 0.0
    ):
        raise ValueError(
            "auto.post_press_delay_sec 는 유한한 0 이상 값이어야: "
            f"{spec.post_press_delay_sec}"
        )
    for field_name in ("approach_timeout_sec", "press_timeout_sec", "home_timeout_sec"):
        value = getattr(spec, field_name)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"auto.{field_name} 는 유한한 양수여야: {value}")
    if spec.motion is not None and spec.left_observation is not None:
        observation = spec.left_observation
        if observation.enabled:
            all_topics = [
                spec.motion.movel_topic,
                spec.motion.home_joint_goal_topic,
                spec.motion.right_command_topic,
                spec.motion.right_status_topic,
                spec.motion.home_signal_topic,
                observation.movel_topic,
                observation.align_signal_topic,
                observation.lock_signal_topic,
                observation.align_status_topic,
                observation.lock_status_topic,
            ]
            if len(all_topics) != len(set(all_topics)):
                raise ValueError(
                    "auto.motion/left_observation MoveL·신호·상태 토픽은 서로 달라야: "
                    f"{all_topics}"
                )
    if spec.head_observation is not None and spec.head_observation.enabled:
        head = spec.head_observation
        all_topics = [
            head.trajectory_topic,
            head.command_topic,
            head.status_topic,
        ]
        if spec.motion is not None:
            all_topics.extend([
                spec.motion.movel_topic,
                spec.motion.home_joint_goal_topic,
                spec.motion.right_command_topic,
                spec.motion.right_status_topic,
                spec.motion.home_signal_topic,
            ])
        if spec.left_observation is not None and spec.left_observation.enabled:
            all_topics.extend([
                spec.left_observation.movel_topic,
                spec.left_observation.align_signal_topic,
                spec.left_observation.lock_signal_topic,
                spec.left_observation.align_status_topic,
                spec.left_observation.lock_status_topic,
            ])
        if len(all_topics) != len(set(all_topics)):
            raise ValueError(
                "auto head/motion/left observation 토픽은 서로 달라야: "
                f"{all_topics}"
            )
    if spec.upper_body_home is not None:
        home = spec.upper_body_home
        home_by_name = dict(zip(home.joint_names, home.joint_positions))
        if spec.motion is not None:
            motion_by_name = dict(
                zip(
                    spec.motion.home_joint_names,
                    spec.motion.home_joint_positions,
                )
            )
            mismatched = {
                name: (motion_by_name[name], home_by_name[name])
                for name in motion_by_name
                if not math.isclose(
                    motion_by_name[name],
                    home_by_name[name],
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
            }
            if mismatched:
                raise ValueError(
                    "auto.motion과 upper_body_home의 arm home 불일치: "
                    f"{mismatched}"
                )
        if (
            spec.head_observation is not None
            and spec.head_observation.enabled
        ):
            head_positions = tuple(
                home_by_name[name]
                for name in spec.head_observation.joint_names
            )
            if head_positions != spec.head_observation.home_positions:
                raise ValueError(
                    "auto.head_observation.home_positions와 "
                    "upper_body_home head 값이 다릅니다"
                )
    return spec


def _resolve_dir(value, anchor_dir: Path) -> Optional[Path]:
    """디렉토리 필드(lib_dir/env_dir): 절대면 그대로, 상대면 anchor 기준."""
    if value is None:
        return None
    path = Path(str(value))
    return (path if path.is_absolute() else (anchor_dir / path)).resolve()


def _resolve_one(value, base_dir: Path) -> str:
    """exterior/env 단일 값 → 절대 USD 경로."""
    text = str(value)
    candidate_path = Path(text)
    looks_like_path = ("/" in text) or (candidate_path.suffix in USD_SUFFIXES)
    if looks_like_path:
        resolved = candidate_path if candidate_path.is_absolute() else (base_dir / candidate_path)
        return str(resolved)
    # stem → base_dir/<stem>.usda|.usd (존재하는 쪽)
    for suffix in USD_SUFFIXES:
        candidate = base_dir / f"{text}{suffix}"
        if candidate.exists():
            return str(candidate)
    return str(base_dir / f"{text}{USD_SUFFIXES[0]}")   # 미존재(빌드 전 등) → .usda 로, 호출측이 검증


def _resolve_value(value, base_dir: Path):
    """단일(str) 또는 목록(list) 값을 절대경로(또는 절대경로 목록)로."""
    if isinstance(value, (list, tuple)):
        return [_resolve_one(item, base_dir) for item in value]
    return _resolve_one(value, base_dir)


def _resolve_section(section, base_dir: Path) -> dict:
    """exteriors/environments 섹션 전체를 라벨→절대경로(또는 목록)로 해석."""
    return {str(label): _resolve_value(value, base_dir)
            for label, value in (section or {}).items()}


def _find_cabin(value, lib_dir: Path) -> str:
    """cabin 명시 override 가 있으면 그것, 없으면 lib_dir/cabin/*.usd[a] 첫 항목."""
    if value:
        return _resolve_one(value, lib_dir)
    matches = sorted(lib_dir.glob("cabin/*.usda")) + sorted(lib_dir.glob("cabin/*.usd"))
    if not matches:
        raise FileNotFoundError(f"cabin USD 없음: {lib_dir}/cabin/*.usd[a]")
    return str(matches[0])


def load_building(building_path):
    """building.yaml → (SceneLibrary, floor_order|None, lib_dir).

    floor_order: building.yaml 에 있으면 그 라벨 풀, 없으면 None(호출측이 *_spec.yaml fallback).
    lib_dir    : spec(*_spec.yaml) 탐색용으로 호출측에 함께 반환.
    """
    building_file = Path(building_path).resolve()
    data = _load_yaml(building_file)
    anchor_dir = building_file.parent

    lib_dir = _resolve_dir(data.get("lib_dir"), anchor_dir)
    if lib_dir is None:
        raise ValueError(f"{building_file}: 'lib_dir' 필수")
    env_dir = _resolve_dir(data.get("env_dir"), anchor_dir) or lib_dir   # 기본 lib_dir

    exteriors = _resolve_section(data.get("exteriors"), lib_dir)
    environments = _resolve_section(data.get("environments"), env_dir)
    if not exteriors:
        print(f"  [config_loader] 경고: exteriors 비어 있음 ({building_file}) — facade-less 씬")

    cabin_usd = _find_cabin(data.get("cabin"), lib_dir)

    floor_order = data.get("floor_order")
    if floor_order is not None:
        floor_order = [str(label) for label in floor_order]

    library = SceneLibrary(cabin_usd=cabin_usd, exteriors=exteriors, environments=environments)
    print(f"  [config_loader] building={building_file}")
    print(f"  [config_loader] lib_dir={lib_dir} cabin={cabin_usd}")
    return library, floor_order, lib_dir


def load_collector(collector_path) -> CollectorRun:
    """collector.yaml → CollectorRun. 소비 스코프별 4블록을 읽어 평면 CollectorRun 으로 채운다.

      mode               : auto | teleop (common/teleop/auto 중 활성 선택; 최상위)
      randomization      : collector 외관 정책 (mode와 같은 최상위, 선택적)
      common: { … }      : 두 모드 공통 — building/seed/max_stop_count/output_dir/record/robot
      teleop: { … }      : leader 수신·모바일 주행 설정
      auto:   { … }      : auto 전용 — episodes/motion/press_sampling/timeouts/save_failures
      schedule: { … }    : run_multifloor.py(trip 검증) 전용 — episodes

    `common.building` 경로는 collector.yaml 기준 상대 허용. (CollectorRun 은 평면 API — §CollectorRun 참조)"""
    collector_file = Path(collector_path).resolve()
    data = _load_yaml(collector_file)
    randomization = parse_randomization(data)
    anchor_dir = collector_file.parent

    common = data.get("common") or {}
    auto_block = data.get("auto")
    schedule = data.get("schedule") or {}

    building = common.get("building")
    if not building:
        raise ValueError(f"{collector_file}: 'common.building' 필수")
    building_path = Path(str(building))
    if not building_path.is_absolute():
        building_path = anchor_dir / building_path

    # output_dir: 절대면 그대로, 상대면 collector.yaml 기준. None 이면 수집 비활성.
    output_value = common.get("output_dir")
    output_dir = str(_resolve_dir(output_value, anchor_dir)) if output_value else None

    mode = str(data.get("mode", "auto")).strip().lower()
    valid_modes = ("auto", "teleop", "inference")
    if mode not in valid_modes:
        raise ValueError(f"mode 는 {valid_modes} 중 하나여야: '{mode}'")
    max_stop_count = _strict_int(
        common.get("max_stop_count", 2), "common.max_stop_count"
    )
    if "slot_spacing" in common:
        print(f"  [config_loader] 경고: {collector_file}: common.slot_spacing은 "
              "더 이상 사용하지 않아 무시합니다. 선택 환경 *_spec.yaml의 "
              "building.floor_spacing을 사용합니다.")
    if max_stop_count < 0:
        raise ValueError(f"common.max_stop_count 는 0 이상이어야: {max_stop_count}")
    task_desc = str(common.get("task_desc", "")).strip()
    if not task_desc:
        raise ValueError("common.task_desc 필수(학습 데이터 annotation)")
    schedule_episodes = _strict_int(
        schedule.get("episodes", 5), "schedule.episodes"
    )
    if schedule_episodes <= 0:
        raise ValueError(f"schedule.episodes 는 양수여야: {schedule_episodes}")
    seed = _strict_int(common.get("seed", 0), "common.seed")
    auto_spec = _parse_auto(auto_block)
    if mode == "auto":
        if auto_spec is None:
            raise ValueError("mode=auto 이면 auto 블록이 필요합니다")
        if auto_spec.motion is None:
            raise ValueError("mode=auto 이면 auto.motion 블록이 필요합니다")

    inference_anchor = str((data.get("inference") or {}).get("spawn_anchor", "button"))
    if inference_anchor not in ("button", "panel"):
        raise ValueError("inference.spawn_anchor must be button or panel")
    return CollectorRun(
        leader=parse_leader_spec((data.get('teleop') or {}).get('leader')),
        inference=InferenceSpec(spawn_anchor=inference_anchor),
        building_path=str(building_path.resolve()),
        task_desc=task_desc,
        episodes=schedule_episodes,                       # schedule 블록(run_multifloor 전용)
        seed=seed,
        max_stop_count=max_stop_count,
        robot=_parse_robot(common.get("robot")),
        mode=mode,
        output_dir=output_dir,
        record=_parse_record(common.get("record")),
        auto=auto_spec,
        randomization=randomization,
    )


# ── robot_interface.yaml 로더 (load_building / load_collector 와 동렬) ──

_VALID_IMAGE_ENCODINGS = ("compressed", "raw")


def _require(mapping: dict, key: str, context: str):
    """robot_interface 필수 키 추출 — 없거나 비면 명확한 에러(fail-fast)."""
    if key not in mapping or mapping[key] in (None, ""):
        raise ValueError(f"robot_interface: '{context}.{key}' 필수")
    return mapping[key]


def _parse_command_in_topics(items) -> list:
    """action.command_in_topics → relay 입력 토픽 목록.

    기존 robot_interface 파일은 이 키가 없어도 유효하다. 단, 키를 선언했다면 다중 action
    병합 계약이므로 비어 있지 않은 문자열 목록이어야 한다.
    """
    if items is None:
        return []
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError(
            "robot_interface: action.command_in_topics 는 비어있지 않은 토픽 목록이어야 합니다"
        )
    topics = [str(topic).strip() for topic in items]
    if any(not topic for topic in topics):
        raise ValueError(
            "robot_interface: action.command_in_topics 에 빈 토픽은 허용되지 않습니다"
        )
    if len(set(topics)) != len(topics):
        raise ValueError(
            f"robot_interface: action.command_in_topics 중복 — {topics}"
        )
    return topics


def _parse_joint_state_pubs(items) -> list:
    """observation.joint_states 목록 → List[JointStatePublish]. 단일 dict 도 관용. None → []."""
    if items is None:
        return []
    if isinstance(items, dict):              # 단일 항목을 목록 없이 쓴 경우 관용 처리
        items = [items]
    parsed = []
    for index, entry in enumerate(items):
        context = f"observation.joint_states[{index}]"
        joints = _require(entry, "joints", context)
        if not isinstance(joints, (list, tuple)) or not joints:
            raise ValueError(f"{context}.joints 는 비어있지 않은 이름 목록이어야: {joints}")
        parsed.append(JointStatePublish(
            topic=str(_require(entry, "topic", context)),
            joints=[str(name) for name in joints],
            rate_hz=float(entry.get("rate_hz", 0.0)),
        ))
    return parsed


def _parse_camera_pubs(items) -> list:
    """observation.cameras 목록 → List[CameraPublish]. None → [](카메라 미발행)."""
    if items is None:
        return []
    if isinstance(items, dict):
        items = [items]
    parsed = []
    for index, entry in enumerate(items):
        context = f"observation.cameras[{index}]"
        encoding = str(entry.get("encoding", "compressed")).lower()
        if encoding not in _VALID_IMAGE_ENCODINGS:
            raise ValueError(
                f"{context}.encoding 은 {_VALID_IMAGE_ENCODINGS} 중 하나여야: '{encoding}'")
        rotation = _strict_int(entry.get("transport_rotation_deg", 0), context + ".transport_rotation_deg")
        if rotation not in (0, 90, 180, 270):
            raise ValueError(f"{context}.transport_rotation_deg must be 0/90/180/270")
        parsed.append(CameraPublish(
            transport_rotation_deg=rotation,
            name=str(_require(entry, "name", context)),
            topic=str(_require(entry, "topic", context)),
            encoding=encoding,
        ))
    return parsed


def load_robot_interface(interface_path) -> RobotInterface:
    """robot_interface.yaml → RobotInterface. Isaac ROS2 브리지 I/O 계약 + 정합성 검증.

    collector.yaml(load_collector)과 같은 순수 yaml 로더지만 대상 파일이 다른 별도 함수
    (load_building / load_collector 와 동렬). 발행 토픽 중복은 fail-fast.
    PLAN_vla_inference_bridge.md §4."""
    interface_file = Path(interface_path).resolve()
    if not interface_file.exists():
        raise FileNotFoundError(f"robot_interface.yaml 없음: {interface_file}")
    data = _load_yaml(interface_file)

    articulation = data.get("articulation") or {}
    transport = data.get("transport") or {}
    action = data.get("action") or {}
    observation = data.get("observation") or {}

    odometry = None
    odom_data = observation.get("odometry")
    if odom_data is not None:
        if odom_data.get("mode") != "fixed_base":
            raise ValueError("observation.odometry.mode must be fixed_base")
        odometry = FixedOdometry(**{
            key: str(_require(odom_data, key, "observation.odometry"))
            for key in ("topic", "frame_id", "child_frame_id")
        })
    joint_states = _parse_joint_state_pubs(observation.get("joint_states"))
    interface = RobotInterface(
        prim_path=str(_require(articulation, "prim_path", "articulation")),
        domain_id=_strict_int(
            transport.get("domain_id", 0), "robot_interface.transport.domain_id"
        ),
        middleware=str(transport.get("middleware", "zenoh")),
        command_topic=str(_require(action, "command_topic", "action")),
        command_in_topics=_parse_command_in_topics(action.get("command_in_topics")),
        joint_states_source=str(observation.get("joint_states_source", "")),
        joint_states=joint_states,
        cameras=_parse_camera_pubs(observation.get("cameras")),
        odometry=odometry,
    )

    # joint_states 그룹이 있으면 source(Isaac 전체 발행 토픽)가 있어야 splitter 가 입력을 받는다.
    if interface.joint_states and not interface.joint_states_source:
        raise ValueError(
            "robot_interface: observation.joint_states 가 있으면 joint_states_source 필수 "
            "(splitter 입력 = Isaac 전체 DOF 발행 토픽)")

    # 정합성: 발행 토픽 중복 금지(같은 토픽 두 발행자 = 충돌). source 와도 겹치면 안 됨.
    publish_topics = [item.topic for item in interface.joint_states] + \
                     [item.topic for item in interface.cameras]
    if interface.odometry:
        publish_topics.append(interface.odometry.topic)
    if interface.joint_states_source:
        publish_topics.append(interface.joint_states_source)
    duplicates = {topic for topic in publish_topics if publish_topics.count(topic) > 1}
    if duplicates:
        raise ValueError(f"robot_interface: 발행 토픽 중복 — {sorted(duplicates)}")

    if interface.command_topic in interface.command_in_topics:
        raise ValueError(
            "robot_interface: action.command_topic 은 command_in_topics 와 달라야 "
            f"(입출력 loop 방지): {interface.command_topic}"
        )

    return interface
