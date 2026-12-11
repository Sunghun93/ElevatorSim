#!/usr/bin/env python3
"""run_multifloor_interactive.py — 다층 조립 + 이벤트 구동(InteractiveElevator) + 로봇 teleop 수집.

run_multifloor(스케줄 trip 검증, 모든 정차층에 섬)와 달리 **실제 로봇 데이터 수집 경로**를
시연한다: 로봇 팔이 hall/cabin 버튼을 물리적으로 눌러 엘리베이터를 구동하고, 그 운행을
HDF5 로 수집한다.

  로봇 팔 → (1) 출발층 hall 버튼 누름 → elevator 호출(summon) → cabin 도착·개방
          → (2) 탑승 후 cabin 의 목적층 버튼 누름 → 목적층 운행(중간 정차 포함)
          → 하차(ALIGHT)→END→DONE

= run_multifloor(SceneLibrary/assemble) + InteractiveElevator(버튼 이벤트 FSM)
  + mode_teleop(로봇 스폰·ROS2 팔 브리지·카메라·레코더).
  teleop은 건물 전체 층을 조립하고 선택한 층들을 순차 운행한 뒤 다음 호출을 받는다.
  auto/inference는 기존 에피소드 정차층만 조립하는 경로를 유지한다.

⚠️ 단일 reset 모델(안정). 다중 에피소드는 키 1(리셋)로 in-place 재시작.

이 파일은 **공통 코어**(씬 조립·엘리베이터 FSM·landing·film cam·키보드 트리거)이며, 모드별 로직
(로봇 스폰·ROS2 팔 브리지·카메라·캡처/저장/리셋)은 모드 클래스(TeleopMode/AutoMode/InferenceMode)에
위임한다. 세 모드는 공통 기계부 `mode_utils.RobotSession` 을 **보유(합성)** 한다
(PLAN_auto_collection §7 B1: 공통 코어 + mode 모듈, 상속→합성. 모드 구조 = utils/MODES.md).

로봇 팔은 **leader teleop**(예: L100, Zenoh)로 구동된다 — L3 브리지(robot/drive_frontier_arm_ros2.py)와
동일한 OmniGraph 를 이 씬에 붙여 `/isaac/joint_command`(JointState) 를 구독한다.
로봇 정의(cfg_module)·USD·수집 카메라·조인트·배치는 모두 collector.yaml 의 `robot` 블록에서 선택한다
(robot-agnostic — frontier 는 기본값, 다른 로봇은 자기 cfg_module 지정).
데이터 수집(T5): `output_dir` 설정 시 운행을 HDF5 로 저장(수집 on/off 단일 스위치) — teleop 키
`1`=녹화 시작 `2`=저장(+자동 리셋) `3`=폐기(+자동 리셋). 숫자키는 Isaac 뷰포트 단축키(P=Parent 등)와
충돌 회피용. `output_dir/<building>_seed<seed>_<timestamp>/episode_%04d.hdf5`. (PLAN_data_collection.md)

컨테이너 실행 (4개 터미널 중 Isaac 항):
    # 전제: (1) host `rmw_zenohd` 라우터 (2) leader bringup (3) L3a 릴레이 가동 중.
    # C++ ROS2 브리지가 rmw_zenoh 를 dlopen 하도록 LD_LIBRARY_PATH 필수.
    LD_LIBRARY_PATH=/opt/ros/jazzy/lib:$LD_LIBRARY_PATH \\
      ./isaaclab.sh -p data/collector/run_multifloor_interactive.py -- --start 1 --target 5
"""
import argparse
import random
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "collector.yaml"),
                    help="collector.yaml 경로(common: building·seed·max_stop_count·robot 등). 층 간격은 환경 spec의 building.floor_spacing. 기본=옆 collector.yaml")
parser.add_argument("--mode", choices=("auto", "teleop", "inference"), default=None,
                    help="collector.yaml mode를 이번 실행에서만 override")
parser.add_argument("--interface", default="", help="inference ROS I/O interface YAML")
parser.add_argument("--start", default=None, help="출발층 override. 생략 시 config 기반 랜덤 샘플")
parser.add_argument("--target", default=None, help="목적층 override. 생략 시 랜덤 샘플")
# ── 로봇 배치 override (기본값은 config robot.spawn; 아래는 선택적 override) ──
parser.add_argument("--robot-standoff", type=float, default=None,
                    help="robot.spawn.standoff override(m). 생략 시 config 값")
parser.add_argument("--robot-lateral", type=float, default=None,
                    help="robot.spawn.lateral override(m). 버튼 향하는 방향 기준 오른쪽 +, 왼쪽 -")
parser.add_argument("--robot-yaw", type=float, default=None,
                    help="robot.spawn.yaw override(deg). 생략 시 config(없으면 hall 버튼 향함)")
# ── 로봇 teleop ROS2 브리지 (L3) ──
parser.add_argument("--command-topic", default="/isaac/joint_command",
                    help="팔 명령 JointState 토픽 (L3a 릴레이 출력)")
parser.add_argument("--domain-id", type=int, default=30,
                    help="ROS_DOMAIN_ID (로봇 ROS 스택과 일치; frontier_robot 기본 30)")
parser.add_argument("--no-arm-bridge", action="store_true",
                    help="ROS2 팔 브리지 비활성(팔 home 고정) — 디버그용")
# ── 런타임 ──
parser.add_argument("--warmup-steps", type=int, default=30, help="bind_physics 전 정착 step")
parser.add_argument("--render-every", type=int, default=2, help="N step 마다 렌더")
parser.add_argument("--render-mode", default="quality",
                    choices=["performance", "balanced", "quality"], help="렌더 품질")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.warmup_steps < 0:
    parser.error("--warmup-steps 는 0 이상이어야 합니다")
if args_cli.render_every <= 0:
    parser.error("--render-every 는 양수여야 합니다")

# config 를 AppLauncher 전에 로드 — robot.cameras 선택 시 카메라 렌더 파이프라인(enable_cameras)은
# 앱 시작 전에 켜야 한다. config_loader/scene_assembler 는 host-safe(pxr 무관)라 앱 전 import 가능.
_ELEVATOR_DIR = Path(__file__).resolve().parents[2] / "elevator"
_UTILS_DIR = Path(__file__).resolve().parent / "utils"     # collector 참조 모듈(config_loader/mode_*/...)
for _support_dir in (_ELEVATOR_DIR, _UTILS_DIR):
    if str(_support_dir) not in sys.path:
        sys.path.insert(0, str(_support_dir))
from config_loader import load_collector, load_building   # noqa: E402  (host-safe, no pxr)
run = load_collector(args_cli.config)
if args_cli.mode is not None:
    run.mode = args_cli.mode
    if run.mode == "auto" and (run.auto is None or run.auto.motion is None):
        parser.error("--mode auto는 config의 auto.motion 블록이 필요합니다")
if run.robot is None:
    raise SystemExit("teleop 수집은 collector.yaml 의 robot 블록(usd) 이 필수입니다 "
                     "(pusher fallback 제거됨).")
if run.mode == 'teleop' and run.leader.enabled:
    # Register graph schemas before the first USD stage, including headless runs.
    args_cli.kit_args = (getattr(args_cli, 'kit_args', '') +
                         ' --enable isaacsim.ros2.bridge').strip()
if run.robot.cameras:
    args_cli.enable_cameras = True   # 카메라 센서 렌더에 필수
    # Register lens USD schemas before the first SchemaRegistry is constructed.
    args_cli.kit_args = (getattr(args_cli, "kit_args", "") +
                         " --enable omni.usd.schema.omni_lens_distortion").strip()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils                          # noqa: E402
from isaaclab.sim import SimulationContext                # noqa: E402
import omni.usd                                           # noqa: E402
import omni.appwindow                                     # noqa: E402  (수집 1/2 키보드 구독)
import carb.input                                         # noqa: E402  (수집 1/2 키보드 구독)
from pxr import Usd, UsdGeom, Gf                          # noqa: E402

# (_ELEVATOR_DIR 는 AppLauncher 전에 이미 sys.path 에 삽입됨 — 아래 elevator 모듈 import 가능)
from elevator_config import ElevatorConfig               # noqa: E402
from elevator_controller import ElevatorController        # noqa: E402
from asset_registry import get_asset_spec_from_dir        # noqa: E402
from scene_assembler import (assemble_cabin, assemble_floors,  # noqa: E402
                             preflight_scene_geometry)
from episode_director import sample_episode               # noqa: E402
from interactive_elevator import InteractiveElevator      # noqa: E402
from landing_door_controller import LandingDoorController # noqa: E402
# config_loader (load_collector/load_building) 는 AppLauncher 전에 이미 import 됨(상단).

# teleop 모드 모듈 — 로봇 스폰·ROS2 팔 브리지·카메라·레코더·per-step 캡처/저장/리셋(위임).
# 세 모드 모두 합성 기반(TeleopMode/AutoMode/InferenceMode, RobotSession 보유). 상속 base 제거 완료.
from mode_teleop import TeleopMode                         # noqa: E402
from mode_auto import AutoMode                             # noqa: E402  (auto 무인 루프 모드)
from mode_inference import InferenceMode                   # noqa: E402  (VLA 정책 추론 모드 — 관측 발행)

SIM_DT = 1.0 / 60.0
ENV_PREFIX = "/World/Env"


def button_geometry(stage, ev, role: str, key: str):
    """(role,key) body prim 의 world 위치 + press 축(local +Y → world). 없으면 None."""
    body = ev.buttons.body_path_for(role, key)
    if body is None:
        return None
    prim = stage.GetPrimAtPath(body)
    xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pos = Gf.Vec3d(xform.ExtractTranslation())
    axis = xform.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0)).GetNormalized()
    return pos, axis


# ─── 임시 촬영용 카메라 (filming) — 메인 뷰포트 카메라와 별개, 매 step pose 추종 ───

def make_film_camera(stage, path: str, focal_length: float):
    """촬영용 USD 카메라 1대 생성. 반환: 매 step look_at 행렬을 Set 할 transform xformOp."""
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(float(focal_length))         # 작을수록 광각(USD 기본 50 ≈ 좁음)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10000.0))   # 근접(1cm)도 안 잘리게
    return UsdGeom.Xformable(camera.GetPrim()).AddTransformOp()


def look_at_matrix(eye: Gf.Vec3d, target: Gf.Vec3d,
                   up: Gf.Vec3d = Gf.Vec3d(0.0, 0.0, 1.0)) -> Gf.Matrix4d:
    """eye 에서 target 을 바라보는 카메라 local→world 행렬(USD 카메라는 -Z 를 바라봄, Z-up).
       row-vector 규약: 각 행 = 카메라 로컬축(+X/+Y/+Z)의 world 방향, 4행 = 위치."""
    forward = (target - eye).GetNormalized()            # 카메라가 보는 방향(= 로컬 -Z)
    right = Gf.Cross(forward, up).GetNormalized()        # 로컬 +X
    true_up = Gf.Cross(right, forward)                   # 로컬 +Y
    matrix = Gf.Matrix4d()
    matrix.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
    matrix.SetRow(1, Gf.Vec4d(true_up[0], true_up[1], true_up[2], 0.0))
    matrix.SetRow(2, Gf.Vec4d(-forward[0], -forward[1], -forward[2], 0.0))
    matrix.SetRow(3, Gf.Vec4d(eye[0], eye[1], eye[2], 1.0))
    return matrix


def main():
    # ── config: run 은 AppLauncher 전 모듈 전역으로 이미 로드됨(enable_cameras 판정 때문) ──
    library, floor_order, lib_dir = load_building(run.building_path)
    print(f"  [config] {args_cli.config} | building={Path(run.building_path).name} "
          f"seed={run.seed} actor={Path(run.robot.usd).name}")

    spec = get_asset_spec_from_dir(lib_dir)
    from source_asset import is_source_assembly, configure_source_appearance
    checked_facades = preflight_scene_geometry(library, spec)
    geometry = spec.geometry
    print(
        f"  [geometry] spec={spec.spec_path} doorway="
        f"{geometry.doorway_width:.3f}x{geometry.doorway_height:.3f}m "
        f"wall_t={geometry.wall_thickness:.3f}m "
        f"door_t={geometry.selected_door_thickness:.3f}m "
        f"cabin_y={geometry.cabin_root_y:.3f}m "
        f"facades_checked={len(checked_facades)}")
    cfg = ElevatorConfig(env_prefix=ENV_PREFIX)
    configure_source_appearance(library, cfg)
    # 중간 정차는 아래에서 sample_episode(max_stops=run.max_stop_count)로 미리 뽑아 압축 슬롯으로
    # 조립하고, FSM 에는 set_planned_stops 로 그 슬롯을 그대로 주입한다(단일 출처). cfg.travel_stop_max
    # (FSM 자체 추첨)는 이 경로에서 쓰지 않는다 — 주입이 우선이라 기본값으로 둔다.
    cfg.slot_spacing = spec.floor_spacing
    label_pool = floor_order or spec.floor_order
    if len(label_pool) < 2:
        raise SystemExit(f"서로 다른 층이 최소 2개 필요합니다: {label_pool}")
    for option_name, floor in (("--start", args_cli.start), ("--target", args_cli.target)):
        if floor is not None and floor not in label_pool:
            raise SystemExit(f"{option_name} 층 '{floor}'가 floor_order에 없음: {label_pool}")
    if args_cli.start is not None and args_cli.target is not None and args_cli.start == args_cli.target:
        raise SystemExit(f"--start와 --target은 서로 달라야 합니다: {args_cli.start}")
    random_gen = random.Random(run.seed)
    # Indicator appearance는 scene 조립/robot spawn RNG와 분리한다. 같은 run.seed에서
    # 안정적으로 파생하되 기존 자산·배치 샘플 순서를 바꾸지 않는다.
    indicator_random = random.Random(run.seed ^ 0x494E4449)

    # device="cpu": physx 동역학이 이미 CPU 에서 돌고 있어(cuda:0 는 compute 라벨일 뿐) ROS2PublishJointState
    #   (auto 의 /joint_states 발행)가 GPU(0) 텐서를 기대하다 'Incompatible device(-1)' 로 실패. CPU 로 명시하면
    #   노드·articulation 모두 CPU 로 정합. 물리 거동은 이미 CPU 라 무변경(작은 씬이라 성능도 충분).
    sim = SimulationContext(sim_utils.SimulationCfg(
        dt=SIM_DT, device="cpu", render=sim_utils.RenderCfg(rendering_mode=args_cli.render_mode)))
    # +y(로비/facade 정면)에서 보기 — hall 버튼 누름이 보이도록(start=slot0, z=0 근방)
    sim.set_camera_view(eye=[2.0, 5.0, 1.8], target=[0.0, 0.3, 1.2])
    if not is_source_assembly(library):
        sim_utils.DomeLightCfg(intensity=800.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=800.0))
        sim_utils.DistantLightCfg(intensity=2000.0).func("/World/light", sim_utils.DistantLightCfg(intensity=2000.0))
    stage = omni.usd.get_context().get_stage()

    # ── 에피소드 결정: start/target + 중간 정차(run.max_stop_count). 압축 FloorModel(=halt 슬롯). ──
    plan, floors, _halt_labels = sample_episode(
        label_pool, cfg.slot_spacing, max_stops=run.max_stop_count, random_gen=random_gen)
    start_floor = args_cli.start or plan.start
    target_floor = args_cli.target or plan.target
    if start_floor == target_floor:
        raise SystemExit(
            f"출발층과 목적층은 서로 달라야 합니다: {start_floor}. "
            "한쪽 CLI override가 무작위 선택 층과 겹쳤습니다."
        )
    if start_floor != plan.start or target_floor != plan.target:
        # CLI 오버라이드 → 같은 규약으로 중간정차 재추첨 후 재구성(진행 순 = 라벨 순서).
        from episode_director import build_episode_floor_model
        from scene_assembler import EpisodePlan
        from stop_selector import select_stops
        stop_count = random_gen.randint(0, max(0, run.max_stop_count))
        stops = select_stops(label_pool, start_floor, target_floor, stop_count, run.seed)
        floors = build_episode_floor_model([start_floor] + stops + [target_floor], cfg.slot_spacing)
        plan = EpisodePlan(start=start_floor, target=target_floor, stops=stops)
    assembly_plan = plan
    if run.mode == 'teleop':
        # Interactive users choose the destination after boarding. Keep every
        # building floor available, in physical bottom-to-top order.
        from episode_director import build_interactive_floor_model
        from scene_assembler import EpisodePlan
        floors = build_interactive_floor_model(label_pool, cfg.slot_spacing, start_floor)
        assembly_plan = EpisodePlan(label_pool[0], label_pool[-1], list(label_pool[1:-1]))
        plan.stops = []  # travel directly to the button selected by the user
    stop_desc = "→".join(plan.stops) if plan.stops else "(직통)"
    print(f"\n=== EPISODE: 호출 {start_floor} → 목적 {target_floor} | 중간정차 {stop_desc} "
          f"| slots={floors.floor_order} ===")

    # ── 조립: cabin(1회) + 슬롯별 facade(+env) ──
    assemble_cabin(stage, ENV_PREFIX, library, start_z=0.0, asset_spec=spec)
    assembled = assemble_floors(
        stage,
        ENV_PREFIX,
        floors,
        assembly_plan,
        library,
        random_gen=random_gen,
        env_dock_y=cfg.env_dock_y,
    )
    print(f"  [assets] building={Path(run.building_path).resolve()}")
    from scene_assembler import assemble_landing_sills
    sills = assemble_landing_sills(stage, ENV_PREFIX, floors, asset_spec=spec)
    print(f"  [assets] landing sills: {len(sills)} (car clearance 5 mm)")
    print(f"  [assets] lib_dir={Path(lib_dir).resolve()} cabin={library.cabin_usd}")
    for label, sources in assembled.items():
        print(
            f"  [assets] floor={label} exterior={sources['exterior'] or '-'} "
            f"environment={sources['env'] or '-'}"
        )

    # Cabin은 hall 호출층(start)이 아니라 목적층(target)에 최초 대기한다.
    # bootstrap부터 reset까지 실제 cabin floor와 indicator idle floor를 일치시킨다.
    cfg.current_floor = target_floor
    from appearance_randomizer import configure_appearance, AppearanceRandomizer
    appearance_catalog = configure_appearance(cfg, run.randomization, run.mode, floors.floor_order)
    ev = ElevatorController(
        stage,
        cfg=cfg,
        spec_override=spec,
        floors_override=floors,
        indicator_random=indicator_random,
    )
    ev.appearance_randomizer = (
        AppearanceRandomizer(ev, run.randomization, run.seed, appearance_catalog)
        if appearance_catalog is not None else None
    )
    if run.mode == 'inference' and ev.appearance_randomizer is not None:
        ev.appearance_randomizer.prepare_next()  # first evaluation selection precedes render warmup
    elevator = InteractiveElevator(controller=ev, verbose=True, continuous=(run.mode == 'teleop'))
    elevator.set_planned_stops(plan.stops)   # FSM halt = 조립된 압축 슬롯과 동일(단일 출처)
    floor_heights = [floors.height(label) for label in floors.floor_order]
    ev.cabin.override_world_limits(min(floor_heights) - 0.5, max(floor_heights) + 0.5)

    # 로봇(dynamic 손) 누름 시 버튼 이상거동 대응:
    #   · 회전(틸트/스핀)은 **구조**로 잡는다 — square 버튼 bezel 을 깊은 보어로(elevator.yaml:
    #     bezel.depth 9mm + inner_size 0.0405 + body.depth 13mm) 만들어 틸트를 기하 봉쇄(빌드 시 반영).
    #   · 여기선 friction μ=0 만 — '자석처럼 손에 붙어 끌려가는' 접선 stiction 제거 + 좁아진 보어에서도
    #     −Y 슬라이드가 마찰로 막히지 않게(누름 자유) 보장.
    # 누름(법선·−Y 슬라이드·5.6N)엔 무영향. [되돌리기] 이 블록만 제거.
    slick = ev.buttons.override_body_friction(friction=0.0)
    print(f"  [robot] button friction ← {slick} body (μ=0.0, combine=min) — 손가락 끌림 차단·보어 슬라이드 자유(누름 무영향)")

    # landing(hall-side) 문 — facade 개구부의 kinematic 패널을 찾아 cabin 문 progress 미러.
    landing = LandingDoorController(stage, cfg, floors)
    landing.discover()
    landing.log_discovery()

    print("=== Discovered buttons ===")
    print(f"  {ev.list_buttons()}")

    # ── hall 버튼 geometry (로봇 배치용; static facade 라 reset 전 USD 로 확정) ──
    hall_role = "hall_" + run.auto.hall_direction if run.mode == "auto" else InteractiveElevator.ROLE_HALL_UP
    hall_geo = button_geometry(stage, ev, hall_role, start_floor)
    if hall_geo is None:
        raise SystemExit(f"hall 버튼 body 없음: {hall_role}:{start_floor} — facade discovery 확인")

    if ((run.mode == "auto" and run.auto.spawn_anchor == "panel")
            or (run.mode == "inference" and run.inference.spawn_anchor == "panel")):
        from panel_spawn import panel_spawn_geometry
        hall_geo = panel_spawn_geometry(stage, ev.buttons, start_floor)
        print(f"[panel_spawn] center={hall_geo[0]} normal={hall_geo[1]}")

    # ── 모드 선택(run.mode): auto=무인 루프(ee_target/MoveIt) | teleop=leader teleop | inference=VLA 정책 추론 ──
    # 세 모드는 동일 hook 인터페이스(spawn/bind_scene/after_reset/.../handle_step) — 코어는 mode 비의존.
    mode_class = {
        "auto": AutoMode,
        "teleop": TeleopMode,
        "inference": InferenceMode,
    }[run.mode]
    teleop = mode_class(run, args_cli, stage, SIM_DT)
    print(f"  [mode] {run.mode} → {mode_class.__name__}")
    teleop.spawn(hall_geo, start_floor)
    teleop.bind_scene(ev, elevator, floors, start_floor, target_floor)

    # ── 물리 시작 ──
    sim.reset()
    teleop.after_reset()   # 로봇 초기 pose(+yaw)·관절 home + joints 검증 + 레코더 셋업
    for _ in range(args_cli.warmup_steps):
        teleop.warmup_hold()
        sim.step()         # 명령 없으면 home 타겟 유지
        teleop.update()
    elevator.bind_physics()
    landing.bind()   # sim.reset 후 kinematic landing 패널 RigidPrim bind + 닫힘 world pose 캡처
    elevator.reset(target_floor)   # cabin/FSM/indicator를 목적층에 원자 park
    if run.mode == 'teleop' or (run.mode == 'auto' and teleop.left_observation is None):
        teleop.session.prepare_appearance()
    print(f"=== cabin parked @ {target_floor} (z={floors.height(target_floor):.2f}) ===")

    # ROS2 팔 브리지의 OnPlaybackTick 은 timeline 이 play 중일 때만 fire → 명시적 play.
    teleop.play_timeline()

    # ── 임시 촬영용 카메라 (filming; 메인 이동 카메라 외 추가) — cabin 패널 추종 ──
    film_cabin_op = make_film_camera(stage, "/World/FilmCam_CabinPanel", focal_length=14.0)
    # cabin 카메라: 사용자가 직접 잡은 world 포즈(= cabin 이 기준층에 있을 때의 시점).
    # cabin 은 z 로만 이동하므로 x,y 는 고정하고 z 만 cabin 상승량만큼 따라 올린다.
    cabin_cam_eye = Gf.Vec3d(-0.72, -1.17, 2.16)
    cabin_cam_target = Gf.Vec3d(0.09, -0.80, 1.70)
    cabin_cam_ref_floor = "1"   # 위 포즈가 맞는 기준 층(cabin 이 이 층에 왔을 때 정확히 이 시점)
    cabin_cam_ref_z = (floors.height(cabin_cam_ref_floor)
                       if cabin_cam_ref_floor in floors.floor_order else 0.0)
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    print(f"  [FilmCam] cabin cam 기준층={cabin_cam_ref_floor}(z={cabin_cam_ref_z:.2f}) → cabin z 추종")

    def update_film_cabin_cam(cabin_z: float):
        """매 step 촬영 카메라 추종. cabin cam = 고정 포즈 + cabin z 추종.
        cabin_z 는 루프에서 캐시한 값 — 매 step 동기화 stall 최소화."""
        cabin_dz = cabin_z - cabin_cam_ref_z   # 기준층 대비 현재 cabin 상승량(z; 캐시값)
        film_cabin_op.Set(look_at_matrix(cabin_cam_eye + world_up * cabin_dz,
                                         cabin_cam_target + world_up * cabin_dz))

    print("=== 촬영 카메라: /World/FilmCam_CabinPanel (뷰포트 카메라 메뉴에서 선택) ===")

    # ── 키보드 트리거 — 처리는 mode.handle_step 에 위임. 코어는 키→플래그 매핑만(모드별 disjoint):
    #    teleop 1=녹화 시작 2=저장 3=폐기 | auto 4=스킵 | inference 5=home hold 토글.
    #    각 모드는 자기 키만 소비(나머지 플래그 무시). 구독 여부/도움말은 모드가 keyboard_triggers/
    #    keyboard_help 로 선택(없으면 teleop 기본: 수집 활성 시 1·2·3).
    _oneshot = {"rec_start": False, "rec_save": False, "rec_discard": False,
                "auto_skip": False, "home_hold": False}
    if getattr(teleop, "keyboard_triggers", teleop.record_active):
        _KEY = carb.input.KeyboardInput

        # 숫자키 사용 — Isaac 뷰포트 단축키(P=Parent 등)와 충돌 회피.
        def _on_key(event, *_a):
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                if event.input == _KEY.KEY_1:
                    _oneshot["rec_start"] = True    # teleop: 녹화 시작
                elif event.input == _KEY.KEY_2:
                    _oneshot["rec_save"] = True      # teleop: 데이터 저장(+자동 리셋)
                elif event.input == _KEY.KEY_3:
                    _oneshot["rec_discard"] = True   # teleop: 데이터 폐기(+자동 리셋)
                elif event.input == _KEY.KEY_4:
                    _oneshot["auto_skip"] = True     # auto: 스킵(에피소드 버림+재스폰)
                elif event.input == _KEY.KEY_5:
                    _oneshot["home_hold"] = True     # inference: home pose hold 토글
            return True

        _kbd = omni.appwindow.get_default_app_window().get_keyboard()
        carb.input.acquire_input_interface().subscribe_to_keyboard_events(_kbd, _on_key)
        print("\n=== 단축키 ===")
        _help = getattr(teleop, "keyboard_help", None)
        for _help_line in (_help() if _help else
                           ["  1     : 녹화 시작",
                            "  2     : 데이터 저장 (+ 자동 리셋·재스폰)",
                            "  3     : 데이터 폐기 (+ 자동 리셋·재스폰)"]):
            print(_help_line)

    print("state          step    cabin_z  arm              dest")

    step = 0
    prev_log_key = None   # HUD: (state, dest) 가 바뀔 때만 출력 (매 step 스팸 방지)
    while simulation_app.is_running():
        # 1) 촬영 카메라 추종 (매 step pose 갱신; 메인 카메라와 별개)
        cabin_z_before_step = ev.cabin.current_z()
        update_film_cabin_cam(cabin_z_before_step)

        # 2) 물리 step + FSM 진행. 팔은 ROS2 브리지(OmniGraph)가 구동 → 루프에서 hold 안 함
        #    (타겟 경합 방지). --no-arm-bridge(디버그)일 때만 teleop.pre_step 이 home 고정.
        teleop.pre_step()
        sim.step(render=(step % args_cli.render_every == 0))
        step += 1
        teleop.update()
        elevator.update(SIM_DT)
        cabin_z_now = ev.cabin.current_z()
        # landing 문 = cabin 문 progress 미러(현재 cabin 층 패널만 동기 개폐)
        landing.apply(cabin_z_now, ev.doors.progress)

        # 3) HUD — 상태(state) 또는 목적층(dest)이 바뀔 때만 1줄 출력
        log_key = (elevator.state, elevator._dest_floor)
        if log_key != prev_log_key:
            prev_log_key = log_key
            teleop.hud_line(step, cabin_z_now)

        # 4) teleop 캡처 + 키 1/2 처리(저장/리셋). 엘리베이터는 로봇 팔(ROS2 teleop)이 버튼을
        #    물리적으로 눌러 구동 — 코어는 캡처/에피소드 경계 트리거만 위임 호출.
        teleop.handle_step(step, _oneshot)

if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Kit shutdown can terminate before Python prints the pending exception.
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()
