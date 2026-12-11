"""InteractiveElevator — 버튼 누름 이벤트로 구동되는 엘리베이터 오케스트레이터 (B2).

기존 `ElevatorController`(5-sub-controller facade)를 **감싸는 wrapper**(composition).
monolithic `start_trip` 을 깨지 않고, 매 step `update(dt)` 에서
  buttons.detect_presses() → FSM 전이 → sub-controller 진행 → USD 동기
를 수행하는 새 진입점을 제공한다.

설계: COLLECTOR_DESIGN.md §4.1 상태기계.

teleop는 다중 목적층과 반복 호출을 처리하고, 수집 모드는 단일 에피소드 종료를 유지한다.
"""

import enum
import random
import sys
from pathlib import Path
from typing import Optional

# sub-controller 들은 elevator/ 의 flat import(`from button_controller import ...`) 규약을
# 따르므로, 그 디렉토리를 import path 에 올린다. (script/isaac_sim/elevator)
# 이 파일은 collector/utils/ 하위 → parents[3] = isaac_sim (utils→collector→data→isaac_sim).
_ELEVATOR_DIR = Path(__file__).resolve().parents[3] / "elevator"
if str(_ELEVATOR_DIR) not in sys.path:
    sys.path.insert(0, str(_ELEVATOR_DIR))

from button_controller import ButtonController       # noqa: E402
from elevator_config import ElevatorConfig          # noqa: E402
from elevator_controller import ElevatorController   # noqa: E402
from stop_selector import select_stops               # noqa: E402  (중간 정차 추첨, 단일 출처)
from trip_controller import _sample_stepped          # noqa: E402  (dwell grid 추첨, 단일 출처)
from episode_director import travel_direction, floor_label_at_progress  # noqa: E402  (다층 방향/카운트)


class ElevatorState(enum.Enum):
    """엘리베이터 운행 FSM 상태 (COLLECTOR_DESIGN §4.1).

    개방 후 dwell 타이머로 닫힘을 시작하며, DOOR_HOLD는 열림 버튼 유지 상태다.
    """

    PARKED       = "PARKED"        # parked 층 대기, 도어 닫힘 — hall call press 대기
    SUMMON_ANIM  = "SUMMON_ANIM"   # 인디케이터 parked→robot 카운트 (cabin 물리 하강 선택)
    DOOR_OPEN    = "DOOR_OPEN"     # 도어 개방 중
    DOOR_HOLD    = "DOOR_HOLD"     # 열림 유지 (열림버튼 홀드 / dwell 타이머)
    DOOR_CLOSE   = "DOOR_CLOSE"    # 도어 폐쇄 중 (재누름 시 DOOR_OPEN 재진입)
    BOARDED_IDLE = "BOARDED_IDLE"  # cabin 내부 floor press 대기
    TRAVEL_MOVE  = "TRAVEL_MOVE"   # cabin 물리 이동 + 인디케이터 동기 (중간 정차 포함)
    ALIGHT_OPEN  = "ALIGHT_OPEN"   # 목적층 개방·대기·폐쇄 사이클
    DONE         = "DONE"          # 에피소드 종료


class InteractiveElevator:
    """버튼 이벤트 구동 엘리베이터 오케스트레이터 (ElevatorController wrapper).

    Parameters
    ----------
    stage, asset_id, cfg, **kwargs
        내부 `ElevatorController` 생성에 그대로 전달 (controller 미주입 시).
    controller
        미리 만든 `ElevatorController` 를 주입하면 그대로 사용(재생성 안 함).
        테스트/외부 조립에서 facade 를 공유할 때 사용.
    """

    State = ElevatorState  # 짧은 참조용 alias (InteractiveElevator.State.PARKED)

    # 버튼 role 상수 (단일 출처 = ButtonController)
    ROLE_HALL_UP   = ButtonController.ROLE_HALL_UP
    ROLE_HALL_DOWN = ButtonController.ROLE_HALL_DOWN
    ROLE_CABIN     = ButtonController.ROLE_CABIN
    KEY_OPEN       = "open"   # cabin 열림(open) 버튼 key (cabin_open_btn → key "open")

    def __init__(
        self,
        stage=None,
        asset_id: Optional[str] = None,
        cfg: Optional[ElevatorConfig] = None,
        controller: Optional[ElevatorController] = None,
        verbose: bool = True,
        continuous: bool = False,
        **kwargs,
    ):
        # 기존 facade 를 소유(composition). 무수정 원칙 유지 — 위임만 한다.
        self.ev = controller or ElevatorController(stage, asset_id, cfg=cfg, **kwargs)
        self.cfg = self.ev.cfg
        self.continuous = continuous

        self._state = ElevatorState.PARKED
        self._elapsed = 0.0          # 현재 상태 진입 후 누적 시간(초) — 전이 타이머용(B2-2+)
        self._verbose = verbose
        self.history: list[ElevatorState] = [ElevatorState.PARKED]  # 전이 추적(검증용)

        # ── 운행 컨텍스트 (trip 단위; reset 으로 초기화) ──
        self._summon_from_floor = None
        self._summon_z_from = self._summon_z_to = 0.0
        self._summon_floor: Optional[str] = None      # hall call 이 들어온 층(robot 층)
        self._summon_direction: Optional[str] = None  # hall call 방향(승객 진행 방향 up/down)
        self._summon_lantern_direction: Optional[str] = None  # 캐빈 접근 방향
        self._pending_hall_calls: list[tuple[str, str]] = []
        self._step_button_events = []
        self._pending_floors: list[str] = []
        self._queue_direction = 0
        self._dest_floor: Optional[str] = None        # cabin 내부에서 확정한 목적층(B2-4)
        self._end_requested = False                   # 외부 END 트리거 수신 여부(B2-7)
        self._alight_closing = False
        self._dir_sign = 1.0                          # cabin '이동' 방향 부호(+up/-down)
        self._cur_floor: Optional[str] = None         # 인디케이터에 마지막 표시한 층

        # ── 도어 개폐 사이클 (B2-3) ──
        self._door_open_done = False   # 현재 DOOR_OPEN 에서 완전 개방 도달 여부(opening→dwell 구분)
        self._door_dwell = 0.0         # 열림 유지 시간(초) — trip 시작 시 grid 추첨(C2)
        self._dwell_elapsed = 0.0      # 완전 개방 후 dwell 누적

        # ── 운행 halt 사이클 (B2-6) ──
        # 외부에서 명시 주입한 중간 정차층(압축 슬롯과 정합 보장; collector 다층 수집 경로).
        # None → travel_stop_max 로 FSM 이 자체 추첨(범용/테스트 경로). set_planned_stops 로 설정.
        self._planned_stops: Optional[list[str]] = None
        self._halts: list[str] = []    # [출발] + 중간정차 + [목적] (진행 순)
        self._halt_idx = 0             # 현재 cabin 이 위치한 halt 인덱스
        self._travel_phase = "moving"  # TRAVEL_MOVE 내부 sub-state(moving/stop_open/stop_dwell/stop_close)
        self._leg_z_from = 0.0         # 현재 이동 구간 시작 z (압축 슬롯) — 인디케이터 progress 카운트용
        self._leg_z_to = 0.0           # 현재 이동 구간 끝 z

    # ─── 상태 조회 ───

    @property
    def state(self) -> ElevatorState:
        return self._state

    @property
    def accepted_hall_call(self):
        """현재 trip에서 PARKED가 접수한 hall 호출 ``(role, floor)``.

        아직 hall 호출을 접수하지 않았으면 None. auto 성공 판정이 단순 상태 변화가 아니라
        의도한 버튼 identity까지 확인할 수 있도록 노출하는 읽기 전용 API다.
        """
        if self._summon_floor is None or self._summon_direction is None:
            return None
        role = (self.ROLE_HALL_UP if self._summon_direction == "up"
                else self.ROLE_HALL_DOWN)
        return role, self._summon_floor

    @property
    def elapsed(self) -> float:
        """현재 상태에 머문 시간(초)."""
        return self._elapsed

    def is_done(self) -> bool:
        return self._state is ElevatorState.DONE

    # ─── 전이 ───

    def _transition(self, new_state: ElevatorState):
        """내부 전이 — 상태 변경 + 타이머 리셋 + 로그 + 이력 기록.

        핸들러와 테스트용 force_state가 공유한다.
        """
        if new_state is self._state:
            return
        if self._verbose:
            print(f"  [InteractiveEV] {self._state.value} → {new_state.value}")
        self._state = new_state
        self._elapsed = 0.0
        self.history.append(new_state)

    def force_state(self, new_state: ElevatorState):
        """테스트/디버그용 수동 상태 전이."""
        self._transition(new_state)

    # ─── 생애주기 ───

    def reset(self, parked_floor: str):
        """Scene and FSM을 one authoritative parked floor로 초기화.

        ⚠️ 물리 바인딩(`bind_physics`)은 sim warmup 이후에 별도 호출해야 하므로
        여기서 호출하지 않는다(타이밍 분리). cabin 위치와 display state는 이
        메서드 안에서 함께 갱신해 episode 사이 stale indicator를 차단한다.
        """
        parked_floor = str(parked_floor)
        if parked_floor not in self.ev.floors.floor_order:
            raise ValueError(
                f"parked floor {parked_floor!r} is not in active floor model "
                f"{self.ev.floors.floor_order}"
            )
        self.ev.lanterns.all_off()
        self.ev.buttons.reset_led_appearance()
        # Hall 심볼·LED 외관은 로봇 접근 전 episode reset에서 한 번 확정한다.
        # press 순간 바꾸면 관측 중이던 버튼 모양이 접촉 프레임에서 달라진다.
        self.ev.buttons.resample_appearance()
        self.ev.doors.close_all()
        self.ev.cabin.reset(self.ev.floors.height(parked_floor))
        self._state = ElevatorState.PARKED
        self._elapsed = 0.0
        self.history = [ElevatorState.PARKED]
        self._summon_floor = None
        self._summon_from_floor = None
        self._summon_z_from = self._summon_z_to = 0.0
        self._summon_direction = None
        self._summon_lantern_direction = None
        self._dest_floor = None
        self._pending_floors.clear()
        self._pending_hall_calls.clear()
        self._step_button_events = []
        self._queue_direction = 0
        self._end_requested = False
        self._alight_closing = False
        self._dir_sign = 1.0
        self._cur_floor = parked_floor
        self._door_open_done = False
        self._door_dwell = 0.0
        self._dwell_elapsed = 0.0
        self._halts = []
        self._halt_idx = 0
        self._travel_phase = "moving"
        self._leg_z_from = 0.0
        self._leg_z_to = 0.0
        self.cfg.current_floor = parked_floor
        self.ev.indicators.resample_style()
        self.ev.indicators.set_display_state(parked_floor, direction=None)
        if self._verbose:
            print(
                f"  [InteractiveEV] reset → PARKED floor={parked_floor} "
                f"display={self.ev.indicators.display_state}"
            )

    def request_end(self):
        """Request completion after opening and fully closing the destination doors.
        An early request is retained until destination arrival.
        """
        self._end_requested = True
        if self._verbose:
            print("  [InteractiveEV] END 트리거 수신")

    def set_planned_stops(self, stops):
        """이 운행(출발→목적)의 중간 정차층을 외부에서 명시 지정.

        압축 FloorModel(N+2 슬롯)을 미리 정한 정차층으로 조립하는 다층 수집 경로에서, 그 슬롯과
        FSM 의 halt 를 **단일 출처**로 묶기 위해 사용한다(`travel_stop_max` 재추첨을 우회 → 이중
        샘플링·빈 슬롯 통과 방지). `None`(기본) 이면 `travel_stop_max` 로 FSM 이 자체 추첨(테스트/standalone).
        라벨은 `floors.floor_order`(슬롯) 안의 값이어야 하며 진행 순으로 준다(목적층=주입 당시 가정한 목적).
        run 단위 설정이라 `reset()` 이 비우지 않는다(에피소드 재시작 시에도 같은 plan 유지)."""
        self._planned_stops = list(stops) if stops is not None else None

    def bind_physics(self):
        """물리 바인딩 위임 — cabin/doors(관절 구동) + buttons(physics 감지) 통합(A7).

        반드시 sim warmup(몇 step 진행) 이후 호출 — 그래야 articulation/RigidPrim 이
        유효한 상태를 읽는다. articulation 없으면 buttons 만 bind(USD 폴백).
        """
        return self.ev.bind_physics()

    # ─── 매 step 진행 ───

    def update(self, dt: float) -> bool:
        """현재 상태의 입력·물리를 진행하고, 에피소드 DONE이면 True를 반환한다."""
        if self.continuous:
            self._step_button_events = self.ev.buttons.detect_presses()
            self._queue_hall_calls(self._step_button_events)
        self.ev.indicators.update(dt)
        self._elapsed += dt
        handler = self._HANDLERS.get(self._state)
        if handler is not None:
            handler(self, dt)
        return self._state is ElevatorState.DONE

    def _button_events(self):
        # Teleop samples edges once so queued hall calls and door handlers share them.
        return (self._step_button_events if self.continuous
                else self.ev.buttons.detect_presses())

    def _queue_hall_calls(self, events):
        serving_here = self._state in (
            ElevatorState.DOOR_OPEN, ElevatorState.DOOR_HOLD,
            ElevatorState.DOOR_CLOSE, ElevatorState.BOARDED_IDLE,
            ElevatorState.ALIGHT_OPEN)
        for role, floor in events:
            if role not in (self.ROLE_HALL_UP, self.ROLE_HALL_DOWN):
                continue
            if floor not in self.ev.floors.floor_order:
                continue
            if serving_here and floor == self._cur_floor:
                continue  # The local door handler serves this call by reopening.
            call = (role, floor)
            if self._state == ElevatorState.SUMMON_ANIM and call == self.accepted_hall_call:
                continue
            if call not in self._pending_hall_calls:
                self._pending_hall_calls.append(call)
                self.ev.buttons.led_on(role, floor)

    def _dispatch_hall_call(self):
        if not self._pending_hall_calls:
            return
        role, floor = self._pending_hall_calls.pop(0)
        self._begin_summon(floor, 'up' if role == self.ROLE_HALL_UP else 'down')

    # ─── 운행 헬퍼 ───

    def _show_floor(self, floor: str):
        """층수와 실제 cabin 이동방향을 한 display state로 갱신."""
        self._cur_floor = floor
        travel = "up" if self._dir_sign >= 0 else "down"
        self.ev.indicators.set_display_state(floor, travel)

    def _label_pool(self):
        """표시·방향용 전체 순차 라벨 풀. 다층: spec.floor_order(건물 전체).
           fallback(호스트 fake/레거시): floors.floor_order."""
        spec = getattr(self.ev, "spec", None)
        return spec.floor_order if spec is not None else self.ev.floors.floor_order

    def _traveling_label(self) -> str:
        """현재 이동 구간의 progress 로 보간한 표시 라벨 — 중간 비-halt 층도 순차 카운트
           (압축 슬롯엔 중간 실층이 물리적으로 없으므로 floor_at 대신 라벨 보간)."""
        span = self._leg_z_to - self._leg_z_from
        progress = 0.0 if abs(span) < 1e-9 else (self.ev.cabin.current_z() - self._leg_z_from) / span
        return floor_label_at_progress(self._label_pool(),
                                       self._halts[self._halt_idx],
                                       self._halts[self._halt_idx + 1], progress)

    def _begin_summon(self, floor: str, direction: str):
        """hall call 접수 → cabin 을 호출층으로 물리 이동 시작 + 점등 + SUMMON_ANIM 진입.
           표시 방향은 parked→호출층의 실제 라벨 순서에서 도출한다.
           압축 슬롯의 물리 z 순서는 실제 층 순서와 반대일 수 있다."""
        self._summon_floor = floor
        self._summon_direction = direction
        self._door_dwell = _sample_stepped(*self.cfg.door_dwell_range)  # per-trip 1회 추첨

        z_from = self.ev.cabin.current_z()
        z_to = self.ev.floors.height(floor)
        self._summon_from_floor = self._cur_floor or self.cfg.current_floor
        self._summon_z_from, self._summon_z_to = z_from, z_to
        direction_label = travel_direction(self._label_pool(), self._summon_from_floor, floor)
        self._dir_sign = 1.0 if direction_label == 'up' else -1.0
        # 호출 버튼과 독립: 캐빈이 위에서 내려오면 down, 아래에서 올라오면 up.
        # 이미 같은 높이에 정차해 있으면 접근 이동이 없으므로 점등하지 않는다.
        self._summon_lantern_direction = (
            None if abs(z_to - z_from) < 1e-6
            else "up" if z_to > z_from else "down"
        )

        self.ev.cabin.start_move(z_from, z_to)
        lantern_direction = self._summon_lantern_direction
        if lantern_direction is not None and self.ev.lanterns.has(floor, lantern_direction):
            self.ev.lanterns.on(floor, lantern_direction)
        if self._verbose:
            print(f"  [InteractiveEV] hall call {direction} @ {floor} "
                  f"→ summon (cabin {z_from:.2f}→{z_to:.2f})")
        self._transition(ElevatorState.SUMMON_ANIM)

    # ─── 상태별 입력·동작·전이 ───

    def _on_parked(self, dt: float):
        """hall call(up/down) press → 해당 버튼 점등 + SUMMON_ANIM. (B2-2)
           parked 중 cabin floor press 는 무시(탑승 전)."""
        if self.continuous:
            self._dispatch_hall_call()
            return
        for role, key in self._button_events():
            if role in (self.ROLE_HALL_UP, self.ROLE_HALL_DOWN):
                direction = "up" if role == self.ROLE_HALL_UP else "down"
                self.ev.buttons.led_on(role, key)
                self._begin_summon(key, direction)
                return  # 한 trip 에 hall call 1건만 접수

    def _on_summon_anim(self, dt: float):
        """cabin 물리 이동 + 인디케이터 parked→robot 카운트. 도착 → 도어 개방 + DOOR_OPEN. (B2-2)"""
        arrived = self.ev.cabin.update(dt)
        self.ev.doors.update(dt)        # 닫힌 문 유지 — 캐빈 drive 목표는 보존(TripController 와 동일)
        span = self._summon_z_to - self._summon_z_from
        progress = (1.0 if abs(span) < 1e-9 else
                    (self.ev.cabin.current_z() - self._summon_z_from) / span)
        self._show_floor(floor_label_at_progress(
            self._label_pool(), self._summon_from_floor, self._summon_floor, progress))
        if arrived:
            self._show_floor(self._summon_floor)
            # 차량 도착 → hall 호출 버튼 소등 (실세계 디테일; 점등은 _on_parked)
            hall_role = (self.ROLE_HALL_UP if self._summon_direction == "up"
                         else self.ROLE_HALL_DOWN)
            self.ev.buttons.led_off(hall_role, self._summon_floor)
            if self._verbose:
                print(f"  [InteractiveEV] arrive @ {self._summon_floor} "
                      f"→ hall LED off ({hall_role}:{self._summon_floor})")
            self.ev.doors.begin_open()
            self._door_open_done = False
            self._dwell_elapsed = 0.0
            self._transition(ElevatorState.DOOR_OPEN)

    # ── 도어 개폐 헬퍼 (B2-3) ──

    def _open_held(self) -> bool:
        """열림(open) 버튼이 지금 '눌린 채 유지' 중인가 — 레벨(변위) 조회.
           detect_presses 는 엣지 전용이라, 홀드 판정은 displacement 레벨로 본다
           (해당 step 에 detect_presses 가 먼저 호출돼 _last_disp 가 갱신돼 있어야 함)."""
        disp = self.ev.buttons.displacement(self.ROLE_CABIN, self.KEY_OPEN)
        return disp is not None and disp >= self.ev.buttons.press_threshold

    def _is_reopen(self, events) -> bool:
        """닫힘/dwell 중 재오픈 트리거 — hall 재호출 또는 열림버튼 누름(엣지)."""
        for role, key in events:
            if role in (self.ROLE_HALL_UP, self.ROLE_HALL_DOWN):
                if not self.continuous or key == self._cur_floor:
                    return True
            if role == self.ROLE_CABIN and key == self.KEY_OPEN:
                return True
        return False

    def _latch_dest(self, events) -> bool:
        """Accept floor selections during boarding and door cycles.

        Continuous teleop queues every distinct floor and keeps its LED on until
        arrival. Episode modes retain the first-destination-only contract.
        Returns whether a new selection was accepted.
        """
        if self.continuous:
            accepted = False
            for role, key in events:
                if role != self.ROLE_CABIN or key not in self.ev.floors.floor_order:
                    continue
                if key in self._pending_floors:
                    continue
                # A floor already being served must not become another trip.
                if key == self._cur_floor and self._state != ElevatorState.TRAVEL_MOVE:
                    continue
                self._pending_floors.append(key)
                self.ev.buttons.led_on(role, key)
                if self._dest_floor is None:
                    self._dest_floor = key
                accepted = True
            return accepted
        if self._dest_floor is not None:
            return False
        for role, key in events:
            if role == self.ROLE_CABIN and key in self.ev.floors.floor_order:
                self._dest_floor = key
                self.ev.buttons.led_on(role, key)
                if self._verbose:
                    print(f"  [InteractiveEV] cabin floor press @ {key} → 목적층 확정")
                return True
        return False

    def _on_door_open(self, dt: float):
        """개방 진행 → 완전 개방 후: 열림버튼 홀드면 DOOR_HOLD, 아니면 dwell→DOOR_CLOSE.
           dwell 중 재누름(hall/열림) 은 타이머 refresh(실세계 도어 메커니즘). (B2-3)"""
        events = self._button_events()   # 엣지 소비 + _last_disp 갱신
        self._latch_dest(events)                     # 문 열린 채 목적 버튼 눌러도 확정(래치)

        if not self._door_open_done:
            if self.ev.doors.update(dt):
                self._door_open_done = True
                self._dwell_elapsed = 0.0
                if self._verbose:
                    print(f"  [InteractiveEV] door fully open @ {self._summon_floor}")
            return

        if self._open_held():
            self._transition(ElevatorState.DOOR_HOLD)
            return

        if self._is_reopen(events):
            self._dwell_elapsed = 0.0   # 재누름 → dwell refresh
        self._dwell_elapsed += dt
        if self._dwell_elapsed >= self._door_dwell:
            self.ev.doors.begin_close()
            self._transition(ElevatorState.DOOR_CLOSE)

    def _on_door_hold(self, dt: float):
        """열림버튼 홀드 동안 개방 유지. 해제 시 dwell 부터 다시 시작(DOOR_OPEN 재진입).
           DOOR_OPEN 재진입 시 _door_open_done=True 라 opening 을 건너뛰고 dwell 로 간다. (B2-3)"""
        self._latch_dest(self._button_events())   # _last_disp 갱신 + 목적층 래치(홀드중 눌러도 확정)
        if self._open_held():
            return
        self._dwell_elapsed = 0.0          # 해제 → dwell 타이머 시작
        self._transition(ElevatorState.DOOR_OPEN)

    def _on_door_close(self, dt: float):
        """폐쇄 진행. 닫히는 도중 재누름(hall/열림) → DOOR_OPEN 재진입(실세계 #1).
           완전 폐쇄 → BOARDED_IDLE. (B2-3)"""
        events = self._button_events()
        self._latch_dest(events)                     # 닫히는 중 눌러도 목적층 확정(닫힘 완료 시 바로 출발)
        if self._is_reopen(events):
            self.ev.doors.begin_open()
            self._door_open_done = False
            self._dwell_elapsed = 0.0
            if self._verbose:
                print("  [InteractiveEV] re-press → 재오픈")
            self._transition(ElevatorState.DOOR_OPEN)
            return
        if self.ev.doors.update(dt):
            if self._summon_floor is not None and self._summon_lantern_direction is not None:
                self.ev.lanterns.off(self._summon_floor, self._summon_lantern_direction)
                self._summon_lantern_direction = None
            if self._dest_floor is not None:
                self._begin_travel()                 # 도어 개폐중 래치된 목적층 → BOARDED_IDLE 생략, 바로 출발
            else:
                # Arrival direction remains visible through the door cycle.
                # Once closed and waiting, stop combined-screen alternation.
                self.ev.indicators.set_display_state(self._cur_floor, direction=None)
                self._transition(ElevatorState.BOARDED_IDLE)   # 미선택 → 닫힌 채 대기

    def _on_boarded_idle(self, dt: float):
        """도어 닫힌 뒤 목적층 미선택 상태 — cabin floor press 받으면 확정 후 TRAVEL_MOVE. (B2-4)
           (도어 개폐중 선택은 _latch_dest 가 이미 처리해 바로 출발하므로 보통 여기로 안 온다.
            floor 버튼만 접수·중간정차 선택은 _begin_travel 내부 — _latch_dest 와 동일 규약.)
           차는 이미 summon 층에 정차·도어 닫힘 상태이므로, hall 재호출(또는 열림버튼) →
           도어 재개방(DOOR_OPEN). DOOR_CLOSE 의 재오픈과 동일 규약 — 닫힌 뒤에도 재호출 가능."""
        events = self._button_events()   # 엣지 1회 소비
        selected = self._latch_dest(events) if self.continuous else False
        if self._is_reopen(events):
            self.ev.doors.begin_open()
            self._door_open_done = False
            self._dwell_elapsed = 0.0
            if self._verbose:
                print("  [InteractiveEV] BOARDED_IDLE 재호출 → 재오픈")
            self._transition(ElevatorState.DOOR_OPEN)
            return
        if not self.continuous:
            selected = self._latch_dest(events)
        if selected:
            self._begin_travel()
        elif self.continuous:
            self._dispatch_hall_call()

    def _select_travel_stops(self, start_floor: str) -> list[str]:
        """출발층→목적층 경로에 끼울 랜덤 중간 정차층(진행 순). cfg.travel_stop_max
           상한으로 0..max 추첨 후 select_stops 로 중간층 선택. seed 고정 시 재현."""
        max_stops = getattr(self.cfg, "travel_stop_max", 0)
        seed = getattr(self.cfg, "travel_stop_seed", None)
        if max_stops <= 0:
            return []
        stop_count = random.Random(seed).randint(0, max_stops)
        return select_stops(self.ev.floors.floor_order, start_floor,
                            self._dest_floor, stop_count, seed)

    def _begin_travel(self):
        """확정된 목적층까지의 halt 플랜 구성 + 첫 구간 이동 시작 + TRAVEL_MOVE 진입. (B2-5/B2-6)
           halts = [출발] + 중간정차 + [목적] (진행 순). 중간 정차마다 도어 사이클.
           중간정차: 주입(set_planned_stops)이 있으면 그것, 없으면 travel_stop_max 로 자체 추첨."""
        start_floor = self._summon_floor          # 탑승 층(=summon 도착 층)
        if self.continuous:
            start_floor = self._cur_floor or start_floor
            order = self.ev.floors.floor_order
            current = order.index(start_floor)
            if not self._queue_direction:
                first = order.index(self._pending_floors[0])
                self._queue_direction = 1 if first > current else -1
            ahead = [f for f in self._pending_floors
                     if (order.index(f) - current) * self._queue_direction > 0]
            if not ahead:
                self._queue_direction *= -1
                ahead = list(self._pending_floors)
            self._dest_floor = min(ahead, key=lambda f: abs(order.index(f) - current))
            stops = []
        else:
            stops = (list(self._planned_stops) if self._planned_stops is not None
                     else self._select_travel_stops(start_floor))
        self._halts = [start_floor] + stops + [self._dest_floor]
        self._halt_idx = 0
        self._travel_phase = "moving"
        if self._verbose:
            stop_str = "→".join(stops) if stops else "(직통)"
            print(f"  [InteractiveEV] travel {start_floor}→{self._dest_floor} "
                  f"| 중간정차: {stop_str}")
        self._start_move_to_next_halt()
        self._transition(ElevatorState.TRAVEL_MOVE)

    def _is_final_halt(self) -> bool:
        return self._halt_idx >= len(self._halts) - 1

    def _start_move_to_next_halt(self):
        """현재 halt → 다음 halt 로 cabin 이동 시작 + 이동 방향 도출.
           방향(_dir_sign)은 압축 슬롯 물리 z(항상 증가)가 아니라 실제 라벨 순서에서 도출."""
        z_from = self.ev.cabin.current_z()
        next_floor = self._halts[self._halt_idx + 1]
        z_to = self.ev.floors.height(next_floor)
        direction = travel_direction(self._label_pool(),
                                     self._halts[self._halt_idx], next_floor)
        self._dir_sign = 1.0 if direction == "up" else -1.0
        self._leg_z_from, self._leg_z_to = z_from, z_to
        self.ev.cabin.start_move(z_from, z_to)

    def _on_travel_move(self, dt: float):
        """halt 사이클: moving → (중간정차면) stop_open→stop_dwell→stop_close → 다음 halt.
           최종 halt(목적층) 도착 시 도어 개방 + ALIGHT_OPEN. (B2-5 직통 + B2-6 중간정차)"""
        if self.continuous:
            self._latch_dest(self._button_events())
        phase = self._travel_phase

        if phase == "moving":
            arrived = self.ev.cabin.update(dt)
            self.ev.doors.update(dt)        # 닫힌 문 유지 — 캐빈 drive 목표는 보존
            self._show_floor(self._traveling_label())   # halt 사이 정수 라벨 순차 카운트
            if arrived:
                self._halt_idx += 1
                self._show_floor(self._halts[self._halt_idx])
                self.ev.doors.begin_open()
                self._door_open_done = False
                if self._is_final_halt():
                    # 목적층 도착 → cabin 목적 버튼 소등 (콜 처리 완료; 실세계 디테일).
                    # hall 버튼이 _on_summon_anim 도착 시 꺼지는 것과 동일 위치/규약.
                    if self._dest_floor is not None:
                        self.ev.buttons.led_off(self.ROLE_CABIN, self._dest_floor)
                        if self._dest_floor in self._pending_floors:
                            self._pending_floors.remove(self._dest_floor)
                        if self._verbose:
                            print(f"  [InteractiveEV] arrive @ {self._dest_floor} "
                                  f"→ cabin LED off ({self.ROLE_CABIN}:{self._dest_floor})")
                    self._transition(ElevatorState.ALIGHT_OPEN)   # 목적층 도착
                else:
                    if self._verbose:
                        print(f"  [InteractiveEV] 중간 정차 @ {self._halts[self._halt_idx]}")
                    self._travel_phase = "stop_open"

        elif phase == "stop_open":
            if self.ev.doors.update(dt):       # 중간 정차 도어 개방 완료
                self._travel_phase = "stop_dwell"
                self._dwell_elapsed = 0.0

        elif phase == "stop_dwell":
            self._dwell_elapsed += dt
            if self._dwell_elapsed >= self._door_dwell:
                self.ev.doors.begin_close()
                self._travel_phase = "stop_close"

        elif phase == "stop_close":
            if self.ev.doors.update(dt):       # 폐쇄 완료 → 다음 halt 로 출발
                self._start_move_to_next_halt()
                self._travel_phase = "moving"

    def _on_alight_open(self, dt: float):
        """At the destination, open, dwell, then close before completing."""
        events = self._button_events()
        if self.continuous:
            self._latch_dest(events)
        reopen = any(role == self.ROLE_CABIN and key == self.KEY_OPEN
                     or role in (self.ROLE_HALL_UP, self.ROLE_HALL_DOWN) and key == self._dest_floor
                     for role, key in events)
        if self._alight_closing:
            if reopen or self._open_held():
                self.ev.doors.begin_open()
                self._alight_closing = False
                self._door_open_done = False
                self._dwell_elapsed = 0.0
            elif self.ev.doors.update(dt):
                self.ev.indicators.set_display_state(self._dest_floor, direction=None)
                if self.continuous and self._pending_floors:
                    self._cur_floor = self._dest_floor
                    self.cfg.current_floor = self._dest_floor
                    self._alight_closing = False
                    self._end_requested = False
                    self._begin_travel()
                elif self.continuous:
                    self._finish_trip_and_park()
                else:
                    self._transition(ElevatorState.DONE)
            return
        if not self._door_open_done:
            if self.ev.doors.update(dt):
                self._door_open_done = True
                self._dwell_elapsed = 0.0
                if self._verbose:
                    print(f"  [InteractiveEV] alight door open @ {self._dest_floor}")
            return
        if reopen or self._open_held():
            self._dwell_elapsed = 0.0
            return
        self._dwell_elapsed += dt
        close_pressed = (self.ROLE_CABIN, 'close') in events
        if self._end_requested or close_pressed or self._dwell_elapsed >= self._door_dwell:
            self.ev.doors.begin_close()
            self._alight_closing = True

    def _finish_trip_and_park(self):
        """Rearm teleop after full closure without resetting physics or appearance."""
        self.cfg.current_floor = self._dest_floor
        self._cur_floor = self._dest_floor
        self._dest_floor = None
        self._pending_floors.clear()
        self._queue_direction = 0
        self._summon_floor = self._summon_from_floor = None
        self._summon_direction = self._summon_lantern_direction = None
        self._end_requested = False
        self._alight_closing = False
        self._door_open_done = False
        self._dwell_elapsed = 0.0
        self._halts = []
        self._halt_idx = 0
        self._travel_phase = "moving"
        self._transition(ElevatorState.PARKED)

    def _on_done(self, dt: float):
        """종료 상태 — 동작 없음."""
        pass

    # 상태 → 핸들러 dispatch (클래스 본문 끝에서 바인딩)
    _HANDLERS = {
        ElevatorState.PARKED:       _on_parked,
        ElevatorState.SUMMON_ANIM:  _on_summon_anim,
        ElevatorState.DOOR_OPEN:    _on_door_open,
        ElevatorState.DOOR_HOLD:    _on_door_hold,
        ElevatorState.DOOR_CLOSE:   _on_door_close,
        ElevatorState.BOARDED_IDLE: _on_boarded_idle,
        ElevatorState.TRAVEL_MOVE:  _on_travel_move,
        ElevatorState.ALIGHT_OPEN:  _on_alight_open,
        ElevatorState.DONE:         _on_done,
    }
