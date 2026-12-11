"""episode_director — per-episode 운행 계획 + 압축 FloorModel 샘플링 (순수 로직).

pxr 무관 — 호스트 단위테스트 대상. 라벨은 **순차 정수**(실제 건물처럼 연속), 물리 슬롯은
slot_spacing 압축으로 표시 번호와 분리한다(거대 z·이동 회피). PLAN_multifloor_impl.md §2 참조.
"""

import random as _random

from floor_model import FloorModel
from scene_assembler import EpisodePlan
from stop_selector import select_stops


def build_episode_floor_model(halt_labels, slot_spacing: float) -> FloorModel:
    """halt 라벨(슬롯 순)을 floor_order 로 갖는 **압축 FloorModel**.

    height(label) = slot_spacing × slot_idx (라벨 숫자와 무관, 항상 bounded).
    ref_floor = 첫 halt(=출발) → height(start)=0.
    """
    if not halt_labels:
        raise ValueError("halt_labels 가 비었습니다")
    return FloorModel(
        floor_order=list(halt_labels),
        base_z=0.0,
        spacing=float(slot_spacing),
        ref_floor=halt_labels[0],
    )


def build_interactive_floor_model(label_pool, slot_spacing: float, start_floor: str) -> FloorModel:
    """All floors in building order, with the robot's initial landing at z=0."""
    if not label_pool or start_floor not in label_pool:
        raise ValueError('interactive start floor must belong to the building')
    return FloorModel(list(label_pool), 0.0, float(slot_spacing), start_floor)


def sample_episode(label_pool, slot_spacing: float, *, max_stops: int = 1, random_gen=None):
    """순차 라벨 풀에서 start≠target 구간 + 랜덤 중간정차를 뽑아 EpisodePlan + 압축 FloorModel 생성.

    label_pool : 순차 라벨 목록(예 ["1","2",...,"10"]), bottom→top.
    slot_spacing : 압축 슬롯 간격(m).
    max_stops  : 중간 정차 상한(0..max 추첨).
    random_gen        : random.Random (재현). None 이면 새로 생성.
    반환: (EpisodePlan, FloorModel, halt_labels)
    """
    chooser = random_gen or _random.Random()
    if len(label_pool) < 2:
        raise ValueError("label_pool 은 최소 2개 라벨 필요")

    start_idx = chooser.randrange(len(label_pool))
    target_idx = chooser.randrange(len(label_pool))
    while target_idx == start_idx:
        target_idx = chooser.randrange(len(label_pool))
    start = label_pool[start_idx]
    target = label_pool[target_idx]

    stop_count = chooser.randint(0, max(0, int(max_stops)))
    stops = select_stops(label_pool, start, target, stop_count,
                         chooser.randrange(2 ** 31))

    plan = EpisodePlan(start, target, stops)
    halt_labels = plan.halts()
    floors = build_episode_floor_model(halt_labels, slot_spacing)
    return plan, floors, halt_labels


def travel_direction(label_pool, start, target) -> str:
    """실제 라벨 순서(bottom→top) 기준 이동 방향(up/down). 압축 슬롯의 물리 z 와 무관 —
       인디케이터 화살표는 이 값으로 표시(압축 시 물리 z 가 항상 증가하므로 z 로 도출하면 안 됨)."""
    start_idx = label_pool.index(start)
    target_idx = label_pool.index(target)
    return "up" if target_idx >= start_idx else "down"


def floor_label_at_progress(label_pool, from_label, to_label, progress: float) -> str:
    """from_label→to_label 구간을 라벨 풀 인덱스로 progress(0..1) 보간한 라벨.
       중간 비-halt 층도 순차로 거쳐 '표시'(인디케이터 카운트; 물리적으론 부재).
       progress<=0 → from_label, >=1 → to_label."""
    from_idx = label_pool.index(from_label)
    to_idx = label_pool.index(to_label)
    if progress <= 0.0:
        return from_label
    if progress >= 1.0:
        return to_label
    current_idx = from_idx + round((to_idx - from_idx) * progress)
    current_idx = max(0, min(len(label_pool) - 1, current_idx))
    return label_pool[current_idx]
