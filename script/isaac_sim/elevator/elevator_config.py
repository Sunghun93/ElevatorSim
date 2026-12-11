"""ElevatorConfig — 엘리베이터 컨트롤러 설정."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ElevatorConfig:
    """엘리베이터 컨트롤러 설정."""

    env_prefix: str = "/World/Env"
    symbol_dir: str = "/workspace/frontier_simulation/source/isaac_sim/symbol"
    # Non-None only when the collector explicitly owns all appearance sampling.
    appearance_policy: Optional[object] = None

    # floor_order is asset-specific — moved to asset_registry.ElevatorAssetSpec.

    # 인디케이터 도메인 랜덤화 풀 — trip 시작 시 각각 random.choice
    # (한 trip 안에서는 고정 → 비현실적 분포 회피, episode/trip 단위로만 변동)
    # 실사 매칭 스타일(2026-08-30, util/make_symbols.py 로 생성):
    #   dot_red(하네다·김화고·오카야마 홀·시나가와·인천 홀), seven_seg_orange(나인트리 OTIS),
    #   seven_seg_blue(인천 캐빈), seven_seg_red(일반), lcd_blue(IBK 홀·양천구청 캐빈),
    #   lcd_white(오카야마 캐빈)
    floor_styles: list[str] = field(
        default_factory=lambda: [
            "seven_seg_white", "dot_orange", "dot_red",
            "seven_seg_orange", "seven_seg_red", "seven_seg_blue",
            "lcd_blue", "lcd_white",
        ]
    )
    # 화살표 애니메이션 variant 수 (예: 1~3) — trip 시작 시 random.choice(1, 2, ..., arrow_variants)
    # 3 = 빨간 도트 화살표 (dot_red 계열과 매칭)
    arrow_variants: list[int] = field(default_factory=lambda: [1, 2, 3])

    # screen_combined는 한 physical plane에서 층수와 방향을 이 주기로 교대 표시한다.
    # direction=None인 parked/idle 상태에서는 층수만 계속 표시한다.
    combined_screen_interval_sec: float = 1.0

    # 높이 모델(base_z/floor_spacing/ref_floor)은 asset 별 값이라
    # ElevatorAssetSpec(=building 섹션, USD 옆 _spec.yaml)으로 이동됨.

    # ── cabin 모션 상수 (kinematic 사다리꼴; 랜덤화 안 함 — 결정 4) ──
    max_speed: float = 0.3       # m/s
    accel: float = 0.2           # m/s^2 (가/감속 대칭)

    # ── 도어 개폐 모션 (kinematic; 랜덤화 안 함) ──
    # 완전 개방(또는 폐쇄) 1회에 걸리는 시간(초). 모든 패널이 동시에 끝나도록
    # 정규화 진행도(0=닫힘,1=열림)로 구동 → 패널 속도 = (자기 이동거리)/door_move_time.
    # two-speed(two_side)는 패널별 openX(이동거리)가 달라 속도가 자동으로 갈림.
    # 값이 클수록 느림
    door_move_time: float = 5.0

    # ── 도메인 랜덤화 (trip 시작 시) ──
    # 도어 개방 유지(승하차) 시간 — (lo, hi, step) grid 추첨, 전 층 동일 (C2)
    door_dwell_range: tuple[float, float, float] = (5.0, 10.0, 0.5)

    # 초기/대기 상태에서 표시할 층
    current_floor: Optional[str] = None

    # ── 운행 중간 정차 (B2-6, InteractiveElevator 전용) ──
    # 목적층까지 이동 중 끼울 랜덤 중간 정차 수의 상한. trip 시작 시 0..max 추첨 후
    # select_stops 로 경로 중간층에서 진행 순으로 선택. 0 이면 직통.
    travel_stop_max: int = 1
    # 정차 추첨 seed. None → trip 마다 랜덤. 고정 int → 재현(테스트/디버그).
    travel_stop_seed: Optional[int] = None

    # ── 버튼 누름 감지 (B1) ──
    # 빌드 시 button.common.press_depth 로 버튼 body 가 [-press_depth, 0] 슬라이드하도록
    # 물리화됨(make_*_button.py). 런타임 감지는 body 의 local Y 변위가 임계를 넘으면 press.
    # 기본 0.002 는 elevator.yaml 의 press_depth 와 일치 — 빌드 값과 다르면 여기서 맞춘다.
    press_depth: float = 0.002
    # press 판정 임계 = press_depth * ratio (완전 눌림 전에 인식하도록 0<ratio<1).
    # 0.7 → LED on 힘 = press_stiffness × press_depth × 0.7 (실측 5~6 N 에 맞춤).
    press_threshold_ratio: float = 0.7
    # release(해제) 임계 = press_depth * ratio. press 임계보다 낮게 둬 히스테리시스로
    # 채터링 방지(눌림→해제 전이는 이 값 아래로 복귀해야 인정). 0 < release < threshold.
    press_release_ratio: float = 0.3
    # 복원 스프링 강성(N/m) fallback. 누른 힘 = stiffness × 변위(m). 빌드 yaml 의
    # button.common.press_stiffness 와 일치(기본 4000). bind_physics 가 joint 에서 실제값을
    # 읽으면 그쪽 우선, 못 읽으면 이 값 사용.
    press_stiffness: float = 4000.0
    # 버튼 body 질량(kg) — 런타임에 모든 버튼 body 에 통일 적용(baked hall 0.02 / cabin 0.5 무시).
    # 같은 pusher 로 hall·cabin 이 일관되게 눌리게 하는 단일 knob(질량이 접촉 응답성을 좌우).
    # press force readout(=강성×변위)은 질량 무관이라 데이터 의미 불변. 낮을수록 잘 눌리나 너무
    # 낮으면 cabin articulation(질량비) 이 빠른 이동 중 불안정할 수 있음(solver iter 32 로 완화).
    # interactive 러너 --button-mass 로 즉시 튜닝. (1kg pusher : 0.05 = 20:1 = 검증된 비율)
    button_body_mass: float = 0.05

    # ── 버튼 LED 외관 도메인 랜덤화 (trip 시작 시 1회 추첨, trip 내 고정) ──
    # button_controller.resample_appearance() 가 아래 풀/범위에서 추첨 → material_factory 가 적용.
    # False 면 기본값(흰 심볼·검정 배경·glow 5) 유지.
    randomize_led_appearance: bool = True
    # Runtime assets cloned from the composed source retain authored base appearance.
    preserve_source_appearance: bool = False
    # 발광(심볼) 색 후보 — trip 마다 random.choice
    led_color_pool: list = field(default_factory=lambda: [
        (1.0, 1.0, 1.0), (1.0, 0.75, 0.25), (0.3, 1.0, 0.45),
        (0.3, 0.65, 1.0), (1.0, 0.35, 0.3),
    ])
    # 발광 세기(HDR 부스트) 범위 — random.uniform(lo, hi)
    led_glow_range: tuple = (3.0, 6.0)
    # 점등 시 배경색 후보 — trip 마다 random.choice (어두운 톤 권장 — 밝으면 배경도 발광)
    led_bg_color_pool: list = field(default_factory=lambda: [
        (0.0, 0.0, 0.0), (0.03, 0.03, 0.03), (0.05, 0.02, 0.0), (0.0, 0.02, 0.04),
    ])

    # ── 다층(multifloor) — PLAN_multifloor_impl.md §3.7 ──
    # (B) 환경 라이브러리 디렉토리 (env_*.usd[a] glob). run_multifloor 가 --env-dir 미지정 시
    # 이 값을 사용(여기 지정하면 CLI 없이 config 로 (B)풀 지정 가능). None 이면 facade-only.
    floor_library_dir: Optional[str] = None
    # 압축 슬롯 간격(m): 물리 슬롯 z = slot_spacing × slot_idx (표시 라벨과 분리)
    # multifloor 실행기는 선택 환경 spec.building.floor_spacing으로 설정한다.
    slot_spacing: float = 3.0
    # (B) 환경을 facade 너머(+y)로 미는 도킹 오프셋(m)
    env_dock_y: float = 0.0
    # 표시 라벨 풀(순차, bottom→top; 인디케이터 텍스처 보유 범위). None 이면 spec.floor_order 사용
    label_pool: Optional[list] = None
    # 에피소드당 중간 정차 상한(0..max 추첨). 0 이면 직통(start→target)
    episode_max_stops: int = 2
    # 한 런에서 돌릴 에피소드 수
    episodes_per_run: int = 5
    # per-episode reset 후 물리 안정화 warmup step 수
    warmup_steps: int = 30
    # per-floor landing(hall-side) 문의 cabin 문 동기 개폐(LandingDoorController) on/off.
    # 빌드는 항상 landing 기하를 포함하므로 기본 on — off 면 landing 문이 닫힌 채 고정.
    landing_door: bool = True
