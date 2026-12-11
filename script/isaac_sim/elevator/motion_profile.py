"""TrapezoidalProfile — kinematic 사다리꼴 속도 프로파일 (순수 로직, USD 비의존).

거리 d 를 가속(accel)→등속(max_speed)→감속(accel) 으로 이동하는 위치 함수.
짧은 거리(d < v_max^2/accel)는 등속 구간이 없는 삼각 프로파일로 자동 전환.
대칭 가/감속 가정. CabinController 가 시간 t 에 대해 position(t) 를 질의해 cabin Z 를 갱신.
"""

from __future__ import annotations


class TrapezoidalProfile:
    def __init__(self, distance: float, max_speed: float, accel: float):
        if distance < 0:
            raise ValueError(f"distance must be >= 0, got {distance}")
        if max_speed <= 0:
            raise ValueError(f"max_speed must be > 0, got {max_speed}")
        if accel <= 0:
            raise ValueError(f"accel must be > 0, got {accel}")

        self.distance = float(distance)
        self.vmax = float(max_speed)
        self.accel = float(accel)

        # 가속+감속만으로 채워지는 최소 거리 = vmax^2/accel (각 1/2)
        min_cruise_distance = self.vmax * self.vmax / self.accel
        if self.distance >= min_cruise_distance:
            # 사다리꼴: 등속 구간 존재
            self.peak = self.vmax
            self.t_acc = self.vmax / self.accel
            self.d_acc = self.vmax * self.vmax / (2.0 * self.accel)
            self.t_cruise = (self.distance - 2.0 * self.d_acc) / self.vmax
        else:
            # 삼각: peak = sqrt(accel*distance) < vmax
            self.peak = (self.accel * self.distance) ** 0.5
            self.t_acc = (self.peak / self.accel) if self.accel > 0 else 0.0
            self.d_acc = self.distance / 2.0
            self.t_cruise = 0.0
        self.t_total = 2.0 * self.t_acc + self.t_cruise

    def position(self, elapsed: float) -> float:
        """경과 시간 elapsed 에서 이동한 거리 (0..distance, 부호 없음)."""
        if elapsed <= 0.0:
            return 0.0
        if elapsed >= self.t_total:
            return self.distance
        if elapsed < self.t_acc:                             # 가속
            return 0.5 * self.accel * elapsed * elapsed
        if elapsed < self.t_acc + self.t_cruise:             # 등속
            return self.d_acc + self.peak * (elapsed - self.t_acc)
        decel_elapsed = elapsed - self.t_acc - self.t_cruise  # 감속
        cruise_distance = self.peak * self.t_cruise
        return self.d_acc + cruise_distance + (
            self.peak * decel_elapsed - 0.5 * self.accel * decel_elapsed * decel_elapsed)

    def done(self, elapsed: float) -> bool:
        return elapsed >= self.t_total
