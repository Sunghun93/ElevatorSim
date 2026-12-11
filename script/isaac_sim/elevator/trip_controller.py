"""TripController — 운행 시퀀스 오케스트레이션 (Phase 3a: 물리 이동 + 위치 동기
인디케이터 + 다구간 정차 도어 개폐 사이클).

책임: '언제 무엇을' 할지 흐름 제어(상태기계). 실제 동작은 sub-controller 에 위임:
    - CabinController.start_move/update : cabin 수직 이동 (kinematic 사다리꼴)
    - DoorController.begin_open/begin_close/update : cabin 도어 개폐 (kinematic 보간)
    - IndicatorController.set_display_state/update : cabin 위치 및 combined 교대 표시
    - HallLanternController.on/off      : 출발층 방향 점등/소등

운행 시퀀스 (A3 고정 스케줄 — 로봇 행동과 무관):
    halts = [start] + floor_stop_list + [target]   (진행 순)
    각 halt: 도어 OPEN → dwell → CLOSE → (마지막이면 완료, 아니면 다음 halt 로 이동)
door_dwell 은 trip 시작 시 1회 추첨, 전 halt 동일(C2). 정차층은 stop_selector 가 선택.

Phase 3a 범위: 컨트롤러 다구간 정차(기존 단일 USD 자산). 중간층 hall 기하/stub,
런타임 조립(A1)은 Phase 3b 에서 추가.
"""

import random
from typing import Optional

from asset_registry import ElevatorAssetSpec
from button_controller import ButtonController
from cabin_controller import CabinController
from elevator_config import ElevatorConfig
from door_controller import DoorController
from floor_model import FloorModel
from hall_lantern_controller import HallLanternController
from indicator_controller import IndicatorController
from stop_selector import select_stops
from episode_director import travel_direction, floor_label_at_progress  # 다층 방향/카운트


def _sample_stepped(lo: float, hi: float, step: float) -> float:
    """[lo, hi] 를 step 격자로 이산화해 균등 추첨 (grid sampling)."""
    if step <= 0 or hi <= lo:
        return lo
    step_count = int(round((hi - lo) / step))
    return round(lo + step * random.randint(0, step_count), 6)


class TripController:

    # 상태기계 (halt 단위 사이클)
    _HALT_OPEN  = "halt_open"     # 현재 halt 도어 개방 중
    _HALT_DWELL = "halt_dwell"    # 현재 halt 도어 개방 유지 (승하차)
    _HALT_CLOSE = "halt_close"    # 현재 halt 도어 폐쇄 중
    _MOVING     = "moving"        # 다음 halt 로 cabin 이동 중

    def __init__(
        self,
        cfg: ElevatorConfig,
        spec: ElevatorAssetSpec,
        floors: FloorModel,
        doors: DoorController,
        buttons: ButtonController,
        indicators: IndicatorController,
        lanterns: HallLanternController,
        cabin: CabinController,
    ):
        self.cfg = cfg
        self.spec = spec
        self.floors = floors
        self.doors = doors
        self.buttons = buttons
        self.indicators = indicators
        self.lanterns = lanterns
        self.cabin = cabin

        self._active = False
        self._done = False
        self._direction = "up"
        self._trip_lantern: Optional[tuple[str, str]] = None
        self._state: Optional[str] = None
        self._timer = 0.0
        self._door_dwell = 0.0
        # 다구간 플랜
        self._halts: list[str] = []
        self._halt_idx = 0
        self._cur_floor: Optional[str] = None
        self._leg_z_from = 0.0          # 현재 이동 구간 z 범위 — 압축 슬롯 인디케이터 카운트용
        self._leg_z_to = 0.0

    # ─── 인디케이터 표시 ───

    def _show_floor(self, floor: str):
        """Apply floor and direction as one complete display state."""
        self.indicators.set_display_state(floor, self._direction)

    def _traveling_label(self) -> str:
        """현재 이동 구간 progress 로 보간한 표시 라벨 — 압축 슬롯의 중간 비-halt 층도 순차 카운트."""
        span = self._leg_z_to - self._leg_z_from
        progress = 0.0 if abs(span) < 1e-9 else (self.cabin.current_z() - self._leg_z_from) / span
        return floor_label_at_progress(self.spec.floor_order,
                                       self._halts[self._halt_idx],
                                       self._halts[self._halt_idx + 1], progress)

    def _is_last_halt(self) -> bool:
        return self._halt_idx >= len(self._halts) - 1

    # ─── 운행 ───

    def start(self, from_floor: str, to_floor: str, direction: Optional[str] = None,
              stop_floor_num: int = 0, stop_seed=None, floor_stop_list=None):
        """운행 시작. halts=[start]+floor_stop_list+[target] 를 구성해, 각 halt 에서
           도어 개폐 사이클을 수행하고 halt 사이를 이동한다.

           direction 은 from→to 높이로 자동 도출(권위)한다. 인자가 주어졌고 이동
           방향과 다르면 경고 후 도출값으로 보정한다 — 화살표↔이동 정합성 보장.
           floor_stop_list 가 주어지면(런타임 조립과 동일 리스트) 그대로 사용, 아니면
           stop_floor_num 개를 stop_seed 로 선택(geometry↔trip 단일 진실원)."""
        if direction is not None and direction not in ("up", "down"):
            raise ValueError("direction must be 'up', 'down', or None")

        z_from = self.floors.height(from_floor)
        z_to = self.floors.height(to_floor)
        derived = travel_direction(self.spec.floor_order, from_floor, to_floor)
        if direction is not None and direction != derived and from_floor != to_floor:
            print(f"  [Elevator] ⚠️ direction='{direction}' 가 이동과 불일치 "
                  f"({from_floor}→{to_floor} 은 '{derived}') → '{derived}' 로 보정")
        direction = derived

        # 정차 플랜 (진행 순) — halts = [start] + floor_stop_list + [target]
        if floor_stop_list is None:
            floor_stop_list = select_stops(self.floors.floor_order, from_floor, to_floor,
                                 stop_floor_num, stop_seed)
        else:
            floor_stop_list = list(floor_stop_list)
        self._halts = [from_floor] + floor_stop_list + [to_floor]
        self._halt_idx = 0

        # per-trip 도메인 랜덤화 (운행 도중 고정)
        self.indicators.resample_style()
        self.buttons.resample_appearance()
        self._door_dwell = _sample_stepped(*self.cfg.door_dwell_range)
        print(f"  [Elevator] door dwell: {self._door_dwell:.2f}s")

        self._direction = direction

        self.cabin.reset(z_from)                 # 출발층 높이에 정지 배치

        self._cur_floor = from_floor
        self._show_floor(from_floor)

        if self.lanterns.has(from_floor, direction):
            self.lanterns.on(from_floor, direction)
            self._trip_lantern = (from_floor, direction)
        else:
            self._trip_lantern = None

        # 출발층 도어 개방으로 시작 (승차)
        self.doors.begin_open()
        self._state = self._HALT_OPEN
        self._timer = 0.0
        self._done = False
        self._active = True
        floor_stop_str = ("→".join(floor_stop_list) if floor_stop_list else "(직통)")
        print(f"  [Elevator] === TRIP {from_floor} → {to_floor} ({direction}) "
              f"z:{z_from:.2f}→{z_to:.2f} | 정차: {floor_stop_str} ===")

    def _finish(self) -> bool:
        """마지막 halt 도어 폐쇄 완료 — 운행 종료."""
        self.buttons.all_off()
        if self._trip_lantern:
            self.lanterns.off(*self._trip_lantern)
        self._done = True
        self._active = False
        print(f"  [Elevator] === TRIP COMPLETE (z={self.cabin.current_z():.2f}) ===")
        return True

    def update(self, dt: float) -> bool:
        """매 프레임 호출. 운행이 막 완료된 프레임에 True."""
        if not self._active or self._done:
            return False

        self.indicators.update(dt)

        state = self._state

        if state == self._HALT_OPEN:
            if self.doors.update(dt):
                self._state = self._HALT_DWELL
                self._timer = 0.0
                print(f"  [Elevator] door open @ {self._cur_floor}")

        elif state == self._HALT_DWELL:
            self._timer += dt
            if self._timer >= self._door_dwell:
                self.doors.begin_close()
                self._state = self._HALT_CLOSE

        elif state == self._HALT_CLOSE:
            if self.doors.update(dt):
                if self._trip_lantern:
                    self.lanterns.off(*self._trip_lantern)
                    self._trip_lantern = None
                if self._is_last_halt():
                    return self._finish()
                # 다음 halt 로 이동
                z_from = self.floors.height(self._halts[self._halt_idx])
                z_to = self.floors.height(self._halts[self._halt_idx + 1])
                self._leg_z_from, self._leg_z_to = z_from, z_to
                self.cabin.start_move(z_from, z_to)
                self._state = self._MOVING
                print(f"  [Elevator] depart {self._halts[self._halt_idx]} → "
                      f"{self._halts[self._halt_idx + 1]}")

        elif state == self._MOVING:
            arrived = self.cabin.update(dt)
            self.doors.update(dt)        # 닫힘(progress 0) 매 프레임 재고정 — cabin kinematic 이동 중 틈 방지
            # 위치 동기 인디케이터 — 압축 슬롯: halt 사이 정수 라벨 순차 카운트
            floor = self._traveling_label()
            if floor != self._cur_floor:
                self._cur_floor = floor
                self._show_floor(floor)
            if arrived:
                self._halt_idx += 1
                self._cur_floor = self._halts[self._halt_idx]
                self._show_floor(self._cur_floor)
                self.doors.begin_open()
                self._state = self._HALT_OPEN
                kind = "arrive" if self._is_last_halt() else "stop"
                print(f"  [Elevator] {kind} {self._cur_floor} "
                      f"(z={self.cabin.current_z():.2f})")

        return False
