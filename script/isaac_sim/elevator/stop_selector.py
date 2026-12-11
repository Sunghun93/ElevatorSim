"""stop_selector — 중간 정차층 선택 (순수 로직, pxr 무관·단위테스트 대상).

운행 경로(start→target) 의 양끝을 제외한 중간층 중에서 stop_floor_num 개를
재현 가능한 seed 로 추첨한다. 반환은 **진행 순**(travel order) 유지.
"""

import random


def select_stops(floor_order, start, target, stop_floor_num, seed) -> list:
    """floor_order(bottom→top) 위에서 start→target 경로의 중간 정차층을 선택.

    - stop_floor_num=0 → [] (직통)
    - start==target    → []
    - 가용 중간층보다 많이 요청하면 clamp + 경고
    - seed 로 재현 가능 (전역 random 과 격리된 지역 RNG)
    """
    start_idx, target_idx = floor_order.index(start), floor_order.index(target)
    if start_idx == target_idx:
        return []
    step = 1 if target_idx > start_idx else -1
    # ⚠️ slice 금지: floor_order[start_idx:target_idx+step:step] 는 하행 target index 0
    #    일 때 target_idx+step=-1 이 '마지막 원소'로 오해석됨 → range 로 명시 생성.
    path = [floor_order[idx] for idx in range(start_idx, target_idx + step, step)]  # 양끝 포함, 진행 순
    intermediate = path[1:-1]                                      # 양끝 제외 = 정차 후보
    pick_count = min(int(stop_floor_num), len(intermediate))
    if int(stop_floor_num) > len(intermediate):
        print(f"  [Elevator] ⚠️ stop_floor_num={stop_floor_num} > 가용 중간층 "
              f"{len(intermediate)} → {pick_count} 로 clamp")
    if pick_count <= 0:
        return []
    picked = set(random.Random(seed).sample(intermediate, pick_count))
    return [floor for floor in intermediate if floor in picked]   # 진행 순 유지
