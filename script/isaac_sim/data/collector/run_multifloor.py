#!/usr/bin/env python3
"""run_multifloor.py — 다층 엘리베이터 per-episode 러너 (컨테이너 실행).

setup(1회): sim 부팅 + 공유 cabin 1회 배치.
per-episode:
    clear_floor_scopes → sample_episode → assemble_floors(facade+env 슬롯)
    → ElevatorController 재생성(압축 FloorModel 주입) → elevator_joint 한계 override
    → sim.reset()+warmup → bind_physics → cabin.reset(start) → 스케줄 trip → 완료

⚠️ 로봇 없이 메커니즘을 검증하려고 **스케줄 trip(TripController.start_trip)** 으로 구동한다.
   실제 데이터 수집은 로봇이 버튼을 눌러 InteractiveElevator(이벤트 구동)로 돌린다(동일 압축-슬롯 로직 공유).

PLAN_multifloor_impl.md §3.2/§3.3. 실행(컨테이너):
    ./isaaclab.sh -p data/collector/run_multifloor.py -- \\
        --lib-dir /workspace/frontier_simulation/source/isaac_sim/assets/elevator/robotis \\
        --env-dir /workspace/frontier_simulation/source/isaac_sim/assets/elevator/lobby \\
        --episodes 3 --seed 0
"""
import argparse
import random
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--config", default=None,
                    help="collector.yaml 경로. 지정 시 building.yaml 기반 config-driven 조립(--lib-dir/--env-dir 무시)")
parser.add_argument("--lib-dir", default=None,
                    help="(--config 없을 때) build_elevator 출력 디렉토리(hall_exterior.usda + cabin/*.usda + *_spec.yaml)")
parser.add_argument("--env-dir", default=None,
                    help="(--config 없을 때) (B) 환경 라이브러리 디렉토리(env_*.usd[a]). 생략 시 cfg.floor_library_dir → facade-only")
parser.add_argument("--episodes", type=int, default=None, help="에피소드 수(생략 시 config/cfg 값)")
parser.add_argument("--seed", type=int, default=None, help="시드(생략 시 config/0)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.episodes is not None and args_cli.episodes <= 0:
    parser.error("--episodes는 양수여야 합니다")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils                        # noqa: E402
from isaaclab.sim import SimulationContext              # noqa: E402
import omni.usd                                         # noqa: E402

# elevator/ flat import 규약 + collector 참조 모듈(utils/) → import path 에 추가
_ELEVATOR_DIR = Path(__file__).resolve().parents[2] / "elevator"
_UTILS_DIR = Path(__file__).resolve().parent / "utils"
for _support_dir in (_ELEVATOR_DIR, _UTILS_DIR):
    if str(_support_dir) not in sys.path:
        sys.path.insert(0, str(_support_dir))

from elevator_config import ElevatorConfig             # noqa: E402
from elevator_controller import ElevatorController      # noqa: E402
from asset_registry import get_asset_spec_from_dir      # noqa: E402
from scene_assembler import (SceneLibrary, assemble_cabin,         # noqa: E402
                             assemble_floors, clear_floor_scopes,
                             preflight_scene_geometry)
from episode_director import sample_episode             # noqa: E402
from landing_door_controller import LandingDoorController  # noqa: E402
# collector-local (이 디렉토리). config_loader 가 elevator/scene_assembler 를 import → 위 sys.path 추가 이후에 둠
from config_loader import load_building, load_collector  # noqa: E402

SIM_DT = 1.0 / 60.0
ENV_PREFIX = "/World/Env"
STEP_LIMIT = 100000


def build_library(lib_dir: Path, env_dir) -> SceneLibrary:
    """build_elevator 출력에서 공유 facade(hall_exterior)+cabin, (B)환경 풀을 모은다."""
    cabin_usds = sorted(lib_dir.glob("cabin/*.usda")) + sorted(lib_dir.glob("cabin/*.usd"))
    if not cabin_usds:
        raise SystemExit(f"cabin USD 없음: {lib_dir}/cabin/*.usd[a]")
    facade_usd = lib_dir / "hall_exterior.usda"
    if not facade_usd.exists():
        raise SystemExit(f"facade 없음: {facade_usd} (build_elevator 가 hall_exterior 를 생성해야 함)")
    env_pool = []
    if env_dir is not None:
        env_root = Path(env_dir)
        env_pool = [str(path) for path in
                    sorted(env_root.glob("env_*.usda")) + sorted(env_root.glob("env_*.usd"))]
    print(f"  [Library] facade={facade_usd.name} cabin={Path(cabin_usds[0]).name} env_pool={len(env_pool)}")
    return SceneLibrary.single(facade_usd=str(facade_usd), cabin_usd=str(cabin_usds[0]), env_pool=env_pool)


def warmup(sim, steps: int):
    for _ in range(steps):
        sim.step()


def run_episode(
    sim, stage, cfg, spec, library, label_pool, random_gen, indicator_random
) -> str:
    """한 에피소드: 조립 → reset → bind → 스케줄 trip → 완료. 반환: 요약 문자열."""
    clear_floor_scopes(stage, ENV_PREFIX)
    plan, floors, halt_labels = sample_episode(label_pool, cfg.slot_spacing,
                                               max_stops=cfg.episode_max_stops, random_gen=random_gen)
    mapping = assemble_floors(stage, ENV_PREFIX, floors, plan, library,
                              random_gen=random_gen, env_dock_y=cfg.env_dock_y)
    from scene_assembler import assemble_landing_sills
    assemble_landing_sills(stage, ENV_PREFIX, floors, asset_spec=spec)
    env_names = [Path(slot['env']).name if slot['env'] else '-' for slot in mapping.values()]
    print(f"  plan: {plan.start} → {plan.target}  halts={halt_labels}  envs={env_names}")

    cfg.current_floor = plan.start
    ev = ElevatorController(
        stage,
        cfg=cfg,
        spec_override=spec,
        floors_override=floors,
        indicator_random=indicator_random,
    )
    # 압축 스택 최대 높이 = (최대 halt 수 - 1) × slot_spacing → cabin joint 한계 override (pre-reset)
    max_halts = cfg.episode_max_stops + 2
    ev.cabin.override_world_limits(-0.5, (max_halts - 1) * cfg.slot_spacing + 0.5)

    # landing(hall-side) 문 — 이 에피소드 슬롯의 패널을 찾아 cabin 문 progress 미러.
    # per-episode 재조립이라 에피소드마다 새로 discover/bind. cfg.landing_door=False 면 no-op.
    landing = LandingDoorController(stage, cfg, floors)
    landing.discover()
    landing.log_discovery()

    sim.reset()
    warmup(sim, cfg.warmup_steps)
    ev.bind_physics()
    landing.bind()
    ev.cabin.reset(floors.height(plan.start))

    ev.start_trip(from_floor=plan.start, to_floor=plan.target, stops=plan.stops)
    step = 0
    while simulation_app.is_running():
        sim.step()
        trip_done = ev.update(SIM_DT)
        # landing 문 = cabin 문 progress 미러(현재 cabin 층 패널만 동기 개폐)
        landing.apply(ev.cabin.current_z(), ev.doors.progress)
        if trip_done:
            break
        step += 1
        if step > STEP_LIMIT:
            print("  [warn] step 상한 초과 — 강제 종료")
            break
    return f"{plan.start}→{plan.target} (steps={step}, z={ev.cabin.current_z():.2f})"


def main():
    cfg = ElevatorConfig(env_prefix=ENV_PREFIX, max_speed=1.5, accel=0.8)
    if args_cli.config:
        run = load_collector(args_cli.config)
        library, floor_order_cfg, lib_dir = load_building(run.building_path)
        spec = get_asset_spec_from_dir(lib_dir)         # 높이 모델 + floor_order fallback
        cfg.episode_max_stops = run.max_stop_count
        episodes = args_cli.episodes or run.episodes
        seed = run.seed if args_cli.seed is None else args_cli.seed
        label_pool = floor_order_cfg or cfg.label_pool or spec.floor_order
        print(f"  [config] {Path(args_cli.config).name} → building={Path(run.building_path).name}")
        print(f"  [config] mode={run.mode} robot_usd={run.robot.usd if run.robot else None} "
              f"output_dir={run.output_dir}  (T4/T5 예약 — 이번 런은 스케줄 trip)")
    else:
        if not args_cli.lib_dir:
            raise SystemExit("--config 또는 --lib-dir 중 하나가 필요합니다")
        lib_dir = Path(args_cli.lib_dir).resolve()
        spec = get_asset_spec_from_dir(lib_dir)         # building.floors → 라벨 풀
        episodes = args_cli.episodes or cfg.episodes_per_run
        seed = 0 if args_cli.seed is None else args_cli.seed
        label_pool = cfg.label_pool or spec.floor_order
        env_dir = args_cli.env_dir or cfg.floor_library_dir   # CLI 우선, 없으면 config
        library = build_library(lib_dir, env_dir)
    # Both --config and --lib-dir use the selected elevator spec, not a
    # collector/default spacing or the separate lobby environment's spec.
    cfg.slot_spacing = spec.floor_spacing
    random_gen = random.Random(seed)
    indicator_random = random.Random(seed ^ 0x494E4449)

    from source_asset import is_source_assembly, configure_source_appearance
    configure_source_appearance(library, cfg)
    checked_facades = preflight_scene_geometry(library, spec)
    geometry = spec.geometry
    print(
        f"  [geometry] spec={spec.spec_path} doorway="
        f"{geometry.doorway_width:.3f}x{geometry.doorway_height:.3f}m "
        f"wall_t={geometry.wall_thickness:.3f}m "
        f"door_t={geometry.selected_door_thickness:.3f}m "
        f"cabin_y={geometry.cabin_root_y:.3f}m "
        f"facades_checked={len(checked_facades)}")

    sim = SimulationContext(sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device))
    sim.set_camera_view(eye=[3.5, -3.5, 2.2], target=[0.0, 1.0, 1.0])
    if not is_source_assembly(library):
        sim_utils.DomeLightCfg(intensity=800.0).func(
            "/World/dome", sim_utils.DomeLightCfg(intensity=800.0))
        sim_utils.DistantLightCfg(intensity=2000.0).func(
            "/World/light", sim_utils.DistantLightCfg(intensity=2000.0))
    stage = omni.usd.get_context().get_stage()

    # ── setup(1회): 공유 cabin 배치 (floors 는 매 에피소드 재조립) ──
    assemble_cabin(stage, ENV_PREFIX, library, start_z=0.0, asset_spec=spec)

    print(f"\n=== multifloor run: {episodes} episodes | label_pool={label_pool} ===")
    for episode_idx in range(episodes):
        print(f"\n---------- EPISODE {episode_idx + 1}/{episodes} ----------")
        summary = run_episode(
            sim,
            stage,
            cfg,
            spec,
            library,
            label_pool,
            random_gen,
            indicator_random,
        )
        print(f"  episode done: {summary}")

    if args_cli.headless:
        print("\n=== ALL EPISODES DONE ===")
        return

    print("\n=== ALL EPISODES DONE — GUI 유지(Ctrl+C/창닫기로 종료) ===")
    while simulation_app.is_running():
        simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    finally:
        if args_cli.headless:
            # Detach Isaac Lab's timeline stop callback before Kit closes the stage.
            SimulationContext.clear_instance()
        simulation_app.close()
