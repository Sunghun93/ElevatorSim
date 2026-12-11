"""FloorModel — 층 ↔ 높이(Z) 매핑 (순수 로직, USD 비의존).

균일 spacing 모델: height(f) = base_z + spacing * (idx(f) - idx(ref_floor)).
floor_order 는 bottom→top 오름차순(= 높이 오름차순)이라고 가정.
인디케이터 위치 동기에서 "진행 방향으로 마지막으로 통과/도달한 층"(B2 규칙)을 제공.
"""

from __future__ import annotations


class FloorModel:
    def __init__(self, floor_order, base_z: float, spacing: float, ref_floor: str):
        self.floor_order = list(floor_order)
        if ref_floor not in self.floor_order:
            raise ValueError(
                f"ref_floor {ref_floor!r} not in floor_order={self.floor_order}")
        self.base_z = float(base_z)
        self.spacing = float(spacing)
        self.ref_floor = ref_floor
        self._ref_idx = self.floor_order.index(ref_floor)

    def height(self, floor: str) -> float:
        try:
            idx = self.floor_order.index(floor)
        except ValueError:
            raise ValueError(f"floor {floor!r} not in floor_order={self.floor_order}")
        return self.base_z + self.spacing * (idx - self._ref_idx)

    def floor_at(self, z: float, direction: float) -> str:
        """진행 방향(up:>=0 / down:<0)으로 z 가 마지막으로 통과/도달한 층 (B2).

        up   : height <= z 인 가장 높은 층
        down : height >= z 인 가장 낮은 층
        floor_order 가 높이 오름차순임을 이용.
        """
        epsilon = 1e-6
        if direction >= 0:
            last_passed = self.floor_order[0]
            for floor in self.floor_order:
                if self.height(floor) <= z + epsilon:
                    last_passed = floor
                else:
                    break
            return last_passed
        last_passed = self.floor_order[-1]
        for floor in reversed(self.floor_order):
            if self.height(floor) >= z - epsilon:
                last_passed = floor
            else:
                break
        return last_passed
