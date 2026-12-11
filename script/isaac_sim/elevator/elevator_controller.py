"""ElevatorController — 5개 sub-controller composition facade.

다양한 엘리베이터 자산에 재사용할 수 있도록, prim 명명 규약 + 자동 탐색 +
수동 등록 override 를 제공한다.

────────────────────────────────────────────────────────────────────────
[USD Prim Naming Convention]   (assemble 스크립트가 따라야 하는 규약)

defaultPrim = /World
<env_prefix>  : 엘리베이터 1대의 루트 (예: /World/Env)

공통: snake_case, 영문 층 식별자는 대문자 (1, 5, B1, B2)

Button
  외부:  floor_<N>_<up|down>_btn               예: floor_5_up_btn
  내부:  cabin_<N|open|close|alarm|...>_btn    예: cabin_5_btn, cabin_open_btn
  기호:  <button>/.../body/symbol               body 앞면 GeomSubset (LED emissive 바인딩 대상, A2)
         (구 자산 fallback: <button>/symbol_decal)

Indicator   (wrapper = placement 컨테이너, 제어 대상은 그 안의 screen plane)
  wrapper:  floor_<N>_indicator (외부) / cabin_indicator (내부)
  plane:    screen_combined            (결합형 — 한 화면)
            screen_number + screen_direction (분리형 — 한 frame 안 2화면)
  컨트롤러는 screen_<kind> plane 을 찾고 부모 wrapper 이름에서 층을 파생.

Hall lantern
  floor_<N>_<up|down>_lantern

Door   (cabin_frame 에 door_joint 으로 묶인 동적 링크 — cabin 따라 이동)
  center / two-speed: cabin_left_door, cabin_right_door
  side (1장):         cabin_single_door
  각 패널에 float cabin:openX (열림 X 변위) attribute.

────────────────────────────────────────────────────────────────────────
[Public API]

    cfg = ElevatorConfig(env_prefix="/World/Env", current_floor="1")
    ctrl = ElevatorController(stage, asset_id="office_9F", cfg=cfg)

    # 버튼 LED — facade 짧은 형
    ctrl.button_led_on("hall_up",   "1")
    ctrl.button_led_on("cabin",     "3")
    ctrl.button_led_off("cabin",    "3")
    ctrl.all_buttons_off()

    # 또는 sub-controller 직접 호출
    ctrl.buttons.led_on("cabin", "3")

    # Hall lantern
    ctrl.lantern_on("1", "up")
    ctrl.lantern_off("1", "up")

    # 운행
    ctrl.start_trip(from_floor="1", to_floor="5", direction="up")
    while running:
        if ctrl.update(dt):
            break
"""

import random
from typing import Optional

from asset_registry import ElevatorAssetSpec, get_asset_spec
from button_controller import ButtonController
from cabin_controller import CabinController
from elevator_config import ElevatorConfig
from door_controller import DoorController
from floor_model import FloorModel
from hall_lantern_controller import HallLanternController
from head_observation import select_head_observation_target
from indicator_controller import IndicatorController
from trip_controller import TripController


class ElevatorController:
    """엘리베이터 인디케이터 + 도어 + 버튼 LED 제어 facade."""

    ROLE_HALL_UP   = ButtonController.ROLE_HALL_UP
    ROLE_HALL_DOWN = ButtonController.ROLE_HALL_DOWN
    ROLE_CABIN     = ButtonController.ROLE_CABIN

    def __init__(
        self,
        stage,
        asset_id: Optional[str] = None,
        cfg: Optional[ElevatorConfig] = None,
        spec_override: Optional[ElevatorAssetSpec] = None,
        usd_path: Optional[str] = None,
        floors_override: Optional[FloorModel] = None,
        indicator_random: Optional[random.Random] = None,
        **kwargs,
    ):
        self.stage = stage
        self.cfg = cfg or ElevatorConfig(**kwargs)
        # spec_override > USD 옆 <stem>_spec.yaml(building.floors) > asset_id 하드코딩
        if spec_override is None and asset_id is None and usd_path is None:
            raise ValueError(
                "ElevatorController requires spec_override or asset_id/usd_path"
            )
        self.spec = spec_override or get_asset_spec(asset_id, usd_path)

        # 높이 모델 (층↔Z) — cabin 이동 + 인디케이터 위치 동기에 공유.
        # 기본: spec(building) 의 true-height 모델. 다층(multifloor) 런타임은 압축 슬롯
        # FloorModel 을 floors_override 로 주입(표시 라벨↔물리 z 분리, PLAN_multifloor_impl §2).
        self.floors = floors_override or FloorModel(
            self.spec.floor_order, self.spec.base_z, self.spec.floor_spacing, self.spec.ref_floor,
        )

        # Sub-controllers
        self.doors      = DoorController(stage, self.cfg)
        self.buttons    = ButtonController(stage, self.cfg)
        self.indicators = IndicatorController(
            stage,
            self.cfg,
            floor_order=self.spec.floor_order,
            random_gen=indicator_random,
        )
        self.lanterns   = HallLanternController(stage, self.cfg)
        self.cabin      = CabinController(stage, self.cfg)
        self._articulation = None        # bind_physics() 에서 생성/공유 (A7)
        self.trip       = TripController(
            self.cfg, self.spec, self.floors,
            doors=self.doors, buttons=self.buttons,
            indicators=self.indicators, lanterns=self.lanterns, cabin=self.cabin,
        )

        # 초기화
        self._discover()
        # baked press_joint 의 깊이/강성을 ElevatorConfig 값으로 덮어써 '실질 제어 = config' 로.
        # (sim.reset() 전 = 컨트롤러 생성 시점이라 PhysX 가 reset 때 override 값을 파싱한다.
        #  baked 자산 파일은 그대로 — 런타임 스테이지에만 override 저작.)
        overridden = self.buttons.override_joint_physics()
        print(f"  [Elevator] button physics ← config: {overridden} press_joint "
              f"(depth={self.cfg.press_depth * 1000:.1f}mm, "
              f"stiffness={self.cfg.press_stiffness:.0f} N/m)")
        mass_patched = self.buttons.override_body_mass(self.cfg.button_body_mass)
        print(f"  [Elevator] button body mass ← config: {mass_patched} body "
              f"@ {self.cfg.button_body_mass} kg (hall·cabin 통일)")
        self.cabin.discover()          # cabin 루트 prim 경로 확정 (현재/레거시 자산)
        self.indicators.build_materials()
        # [A] 버튼 LED material 을 sim.reset() 전에 1회 생성+바인딩(이후 런타임은 scale 만 토글).
        #     런타임 재바인딩이 버튼 body 를 물리 리셋해 pusher 를 삼키던 문제의 해법.
        self.buttons.setup_led_materials()
        self.doors.close_all()
        self.indicators.apply_idle_state()
        # cabin 을 초기 표시 층 높이에 배치 (지정 시)
        if self.cfg.current_floor and self.cfg.current_floor in self.spec.floor_order:
            self.cabin.reset(self.floors.height(self.cfg.current_floor))

    # ─── Discovery (single traversal → 각 controller 에 라우팅) ───

    def _discover(self):
        prefix = self.cfg.env_prefix
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if not path.startswith(prefix):
                continue
            name = prim.GetName()
            if self.doors.try_register(name, path):
                continue
            if self.buttons.try_register(name, path):
                continue
            if self.lanterns.try_register(name, path):
                continue
            if self.indicators.try_register(name, path):
                continue

        self.indicators.finalize_discovery()
        self.indicators.validate_symbols()
        self._log_discovery()

    def _log_discovery(self):
        print(f"  [Elevator] discovery under {self.cfg.env_prefix}:")
        self.buttons.log_discovery()
        self.buttons.log_press_bodies()
        self.lanterns.log_discovery()
        self.doors.log_discovery()
        self.indicators.log_discovery()

    # ─── Physics bind (A7) — sim.reset() 후 1회 ───

    def bind_physics(self) -> bool:
        """sim.reset() + warmup 이후 1회 호출. env_prefix 아래 articulation(=cabin) 핸들을
        생성해 cabin/doors 를 관절 구동으로, buttons 를 physics 포즈 감지로 일괄 bind 한다.
        articulation 이 없으면(레거시 USD 자산) buttons 만 bind 하고 cabin/door 는 USD 폴백 유지.
        반환: cabin+doors 관절 bind 성공 여부."""
        from isaacsim.core.prims import Articulation
        from pxr import Usd, UsdPhysics

        root_path = None
        env_prim = self.stage.GetPrimAtPath(self.cfg.env_prefix)
        if env_prim.IsValid():
            for prim in Usd.PrimRange(env_prim):
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    root_path = str(prim.GetPath())
                    break

        if root_path is None:
            print(f"  [Elevator] articulation root 없음 ({self.cfg.env_prefix}) "
                  f"— cabin/door 는 USD 폴백, buttons 만 bind")
            self.buttons.bind_physics()
            return False

        articulation = Articulation(root_path)
        articulation.initialize()
        self._articulation = articulation
        cabin_bound = self.cabin.bind(articulation)
        doors_bound = self.doors.bind(articulation)
        button_count = self.buttons.bind_physics()
        print(f"  [Elevator] bind_physics: root={root_path} | cabin={cabin_bound} "
              f"doors={doors_bound} buttons={button_count}")

        # 초기 표시 층 높이로 재배치(관절 목표). bind 후이므로 elevator_joint 로 명령됨.
        if self.cfg.current_floor and self.cfg.current_floor in self.spec.floor_order:
            self.cabin.reset(self.floors.height(self.cfg.current_floor))
        return cabin_bound and doors_bound

    # ─── Manual override (규약에 맞지 않는 자산용) ───

    def register_hall_button(self, floor: str, direction: str, prim_path: str):
        self.buttons.register_hall(floor, direction, prim_path)

    def register_cabin_button(self, key: str, prim_path: str):
        self.buttons.register_cabin(key, prim_path)

    def register_hall_lantern(self, floor: str, direction: str, prim_path: str):
        self.lanterns.register(floor, direction, prim_path)

    def register_door_panel(self, panel_path: str):
        self.doors.register(panel_path)

    def register_indicator(
        self, location: str,
        combined: Optional[str] = None,
        number: Optional[str] = None,
        direction: Optional[str] = None,
    ):
        self.indicators.register(
            location, combined=combined, number=number, direction=direction,
        )

    # ─── 짧은 형 forwarding API ───

    def button_led_on(self, role: str, key: str):
        self.buttons.led_on(role, key)

    def button_led_off(self, role: str, key: str):
        self.buttons.led_off(role, key)

    def all_buttons_off(self):
        self.buttons.all_off()

    def lantern_on(self, floor: str, direction: str):
        self.lanterns.on(floor, direction)

    def lantern_off(self, floor: str, direction: str):
        self.lanterns.off(floor, direction)

    def start_trip(self, from_floor: str, to_floor: str, direction: Optional[str] = None,
                   stop_floor_num: int = 0, stop_seed=None, stops=None):
        """direction 은 from→to 로 자동 도출됨(생략 가능). 주면 검증/보정에만 사용.
           stops 명시 시 그대로 사용(런타임 조립과 동일), 아니면 stop_floor_num/seed 로 선택."""
        self.trip.start(from_floor, to_floor, direction,
                        stop_floor_num=stop_floor_num, stop_seed=stop_seed,
                        floor_stop_list=stops)

    def update(self, dt: float) -> bool:
        return self.trip.update(dt)

    # ─── 인트로스펙션 ───

    def list_buttons(self) -> dict[str, list[str]]:
        return self.buttons.list_buttons()

    def list_indicators(self) -> dict[str, str]:
        return self.indicators.list_indicators()

    def head_observation_target(
        self,
        floor: str,
        direction: str,
        target: str = "auto",
        priority=("indicator", "hall_lantern"),
    ):
        """Select exactly one physical indicator screen or hall-lantern lens.

        ``auto`` follows ``priority``; the default deliberately selects an
        indicator when both assets exist. No combined or synthetic ROI is
        created.
        """
        return select_head_observation_target(
            indicator_path=self.indicators.observation_target_path(
                f"hall:{floor}"
            ),
            hall_lantern_path=self.lanterns.observation_target_path(
                str(floor), str(direction)
            ),
            target=target,
            priority=priority,
        )
