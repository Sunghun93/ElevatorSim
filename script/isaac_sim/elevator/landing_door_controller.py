"""LandingDoorController — 승강장(hall-side) 문 = cabin 문 progress 미러 구동.

landing 패널 = facade(hall_exterior) 개구부 +Y 에 박힌 **kinematic RigidBody**
(make_landing_door — joint 없음, cabin 문과 형상·치수 동일). 자체 상태머신 없이
cabin 문 progress(0~1) 를 그대로 미러한다 → 닫히다 재개방·부분개방 등 모든 거동을
자동 상속(별도 로직 불필요).

각 슬롯 facade 가 동일 landing leaf 를 참조하므로 패널은 층마다 1세트 존재:
    {env_prefix}/floor_<label>/facade/landing_door/landing_(left|right)_door
컨트롤러는 prim 이름으로 패널을 찾고, 조상 scope `floor_<label>` 에서 층 라벨을 파생한다.

구동(물리): kinematic body 는 set_world_poses 로만 움직인다(USD translate 무시) →
sim.reset() 후 RigidPrim view 로 bind, 닫힘 world pose 를 캡처하고, 매 step **현재 cabin
층 패널만** closed + progress×openX(world X 변위), 타층은 닫힘으로 set 한다.

설계 근거: docs/failures/2026-06-18-door-articulation-and-drive (정확 pose + 안 밀림 →
kinematic) + 2026-06-18-landing-door-lobby-side (샤프트 -Y 배치). 위치 계산(_target_x_list /
_nearest_floor)은 순수 함수로 분리해 host 단위테스트가 가능하다(isaacsim/torch 는 bind/apply 내부 lazy import).

Prim 명명 규약:
    landing_left_door / landing_right_door  + float landing:openX(열림 X 변위) attribute.
"""

import re

# 패널 prim 경로 → (층 라벨, 좌/우). whole-segment `floor_<label>`.
_LANDING_PANEL_RE = re.compile(
    r"/floor_(?P<floor>[^/]+)/facade/landing_door/landing_(?P<side>left|right)_door$")

# cabin 이 한 층 슬롯에 '정렬'됐다고 볼 Z 허용오차(m). 슬롯 간격보다 충분히 작게.
_FLOOR_ALIGN_TOL = 0.25


def _nearest_floor(cabin_z, floor_z_map, tol=_FLOOR_ALIGN_TOL):
    """cabin_z 에 가장 가까운(±tol 이내) 층 라벨. 어느 층과도 멀면 None(전 층 닫힘 유지)."""
    nearest_floor = None
    nearest_dist = tol
    for floor, floor_z in floor_z_map.items():
        dist = abs(cabin_z - floor_z)
        if dist <= nearest_dist:
            nearest_floor = floor
            nearest_dist = dist
    return nearest_floor


def _target_x_list(closed_x_list, open_x_list, floor_list, cabin_floor, progress):
    """패널별 목표 world X = 닫힘X + (현재 cabin 층이면 progress, 아니면 0) × openX.

    순수 함수(numpy/torch 불요) — 입력 3개 리스트는 같은 길이/순서(패널별 정렬).
    """
    targets = []
    for closed_x, open_x, floor in zip(closed_x_list, open_x_list, floor_list):
        ratio = progress if (cabin_floor is not None and floor == cabin_floor) else 0.0
        targets.append(closed_x + ratio * open_x)
    return targets


class LandingDoorController:
    """슬롯별 landing 패널 자동 탐색 + cabin 문 progress 미러(kinematic set_world_poses)."""

    def __init__(self, stage, cfg, floors):
        self.stage = stage
        self.cfg = cfg
        self.floors = floors
        self.env_prefix = cfg.env_prefix
        # cfg.landing_door=False 면 컨트롤러 전체 no-op (landing 문은 빌드된 닫힘 상태로 고정).
        self._enabled = bool(getattr(cfg, "landing_door", True))
        self._panel_paths: list[str] = []       # discover 순서(= view row 순서)
        self._floor_of: dict[str, str] = {}     # path -> 층 라벨
        self._open_x: dict[str, float] = {}     # path -> landing:openX(열림 X 변위)
        self._floor_z: dict[str, float] = {}    # 층 라벨 -> 슬롯 Z(정렬 판정용)
        # bind 후 캐시 (apply 매 step 재계산 회피)
        self._view = None                       # RigidPrim batched view
        self._closed_pos = None                 # (N,3) 닫힘 world 위치 tensor
        self._closed_quat = None                # (N,4) 닫힘 world 자세 tensor(회전 없음)
        self._closed_x_list: list[float] = []
        self._open_x_list: list[float] = []
        self._floor_list: list[str] = []
        self._bound = False

    # ─── Discovery (pxr only — host 가능) ───

    def discover(self) -> int:
        """env_prefix 아래 landing 패널을 모두 찾아 층/openX 를 등록. 반환: 패널 수.
           cfg.landing_door=False 면 0 (이후 bind/apply 자동 no-op)."""
        if not self._enabled:
            return 0
        for prim in self.stage.Traverse():
            if prim.GetName() not in ("landing_left_door", "landing_right_door"):
                continue
            path = str(prim.GetPath())
            if not path.startswith(self.env_prefix):
                continue
            match = _LANDING_PANEL_RE.search(path)
            if not match:
                continue
            floor = match.group("floor")
            attr = prim.GetAttribute("landing:openX")
            open_x = float(attr.Get()) if attr and attr.IsValid() and attr.Get() is not None else 0.0
            self._panel_paths.append(path)
            self._floor_of[path] = floor
            self._open_x[path] = open_x
        self._floor_z = {floor: self.floors.height(floor)
                         for floor in set(self._floor_of.values())
                         if floor in self.floors.floor_order}
        return len(self._panel_paths)

    def log_discovery(self):
        if not self._enabled:
            print("    landing_panels: (sync off — cfg.landing_door=False)")
            return
        floors = sorted(set(self._floor_of.values()))
        print(f"    landing_panels: {len(self._panel_paths)} panel(s) @ floors {floors}")

    # ─── Physics bind (sim.reset() 후 1회) ───

    def bind(self) -> bool:
        """RigidPrim batched view 생성 + 닫힘 world pose 캡처. 패널 없으면 False.

        kinematic 패널은 set_world_poses 로만 구동되므로, 시작(닫힘) 시점의 world 위치/자세를
        한 번 캡처해 두고 apply 가 그 X 만 변위시킨다.
        """
        if not self._enabled:
            return False
        if not self._panel_paths:
            print("  [Landing] bind skip: landing 패널 없음(door 미선택 자산?)")
            return False
        from isaacsim.core.prims import RigidPrim
        self._view = RigidPrim(self._panel_paths)   # 명시 리스트 → row 순서 = _panel_paths
        positions, orientations = self._view.get_world_poses()
        self._closed_pos = positions.clone()
        self._closed_quat = orientations.clone()
        self._closed_x_list = [float(self._closed_pos[row, 0]) for row in range(len(self._panel_paths))]
        self._open_x_list = [self._open_x[path] for path in self._panel_paths]
        self._floor_list = [self._floor_of[path] for path in self._panel_paths]
        self._bound = True
        print(f"  [Landing] bound: {len(self._panel_paths)} panel(s), floors={sorted(self._floor_z)}")
        return True

    # ─── Drive (progress 미러) ───

    def apply(self, cabin_z: float, progress: float):
        """현재 cabin 층 패널 = closed + progress×openX, 타층 닫힘. kinematic set_world_poses.

        cabin_z = ev.cabin.current_z(), progress = ev.doors.progress (cabin 문 진행도).
        """
        if not self._bound:
            return
        cabin_floor = _nearest_floor(cabin_z, self._floor_z)
        target_x = _target_x_list(self._closed_x_list, self._open_x_list,
                                  self._floor_list, cabin_floor, progress)
        positions = self._closed_pos.clone()
        for row, x_value in enumerate(target_x):
            positions[row, 0] = x_value
        self._view.set_world_poses(positions, self._closed_quat)
