"""DoorController — cabin 도어(articulation 링크) 자동 탐색 + 개폐 제어.

도어 패널 = cabin_frame 에 door_joint(Prismatic X)로 묶인 동적 링크(빌더 A3).
cabin 과 함께 이동(joint follow)하고, 개폐는 joint 를 **위치-설정(kinematic)** 으로 구동:
    닫힘 = joint 0(authored 만남 x=0),  열림 = cabin:openX 변위.
⚠️ cabin(_set_elevator_kinematic)과 동일하게 set_joint_positions 로 정확히 구동한다 —
force-drive(target 만)는 cabin 의 kinematic 이동/추종오차로 닫힘이 살짝 덜 돼 중앙에
틈이 남는다(= docs/failures 의 z=0.50 과 동일 원인). 시간 구동: begin_open/begin_close
로 target 지정 후 update(dt) 가 진행도(0~1)를 전진시켜 보간. close_all/open_all 즉시 스냅.

레거시(joint 없는 자산) 폴백: USD translate X 직접 보간(_set_x).

Prim 명명 규약:
    cabin_(left|right|single)_door  + 각 패널 door_joint = '<panel>_joint'
    각 패널에 float cabin:openX (열림 시 X 변위) attribute.
"""

import re

from pxr import Gf, UsdGeom

from elevator_config import ElevatorConfig


_RE_DOOR = re.compile(r"^cabin_(left|right|single)_door$")


class DoorController:

    def __init__(self, stage, cfg: ElevatorConfig):
        self.stage = stage
        self.cfg = cfg
        self._panels: list[str] = []
        self._closed_x: dict[str, float] = {}   # path -> 닫힘 X (authored translate X)
        self._open_x: dict[str, float] = {}      # path -> 열림 X (closed + cabin:openX)
        self._captured = False
        # 개폐 애니메이션 상태: 0=닫힘, 1=열림 (정규화 진행도)
        self._progress = 0.0
        self._target = 0.0
        move_time = max(float(getattr(cfg, "door_move_time", 1.5)), 1e-3)
        self._speed = 1.0 / move_time            # 진행도/초
        # ─ articulation bind (A5) ─ 미바인딩이면 레거시 USD translate 경로 사용.
        self._art = None
        self._bound = False
        self._joint_idx: dict[str, int] = {}        # panel_path -> door_joint DOF index
        self._displacement: dict[str, float] = {}   # panel_path -> 열림 변위(cabin:openX)

    # ─── Discovery ───

    def try_register(self, name: str, path: str) -> bool:
        """traverse 콜백: 이름이 도어 패널 패턴이면 등록하고 True."""
        if _RE_DOOR.match(name):
            self._panels.append(path)
            return True
        return False

    def register(self, panel_path: str):
        """규약을 따르지 않는 자산용 수동 등록."""
        self._panels.append(panel_path)

    def log_discovery(self):
        print(f"    door_panels  : {len(self._panels)} panel(s)")

    # ─── Articulation bind (A5) ───

    def bind(self, articulation) -> bool:
        """공유 articulation 핸들을 받아 패널별 door_joint DOF + 열림 변위를 매핑한다.
        bind 후 _apply_progress 는 USD translate 대신 door_joint 위치 목표를 설정.
        조인트 이름 = '<panel_leaf>_joint' (make_two_side_opeining_door, A3).
        변위 = cabin:openX (resetXformStack 로 translate op 이 없어도 attr 로 직접 읽음).
        반환: bind 성공 여부(매핑된 패널이 1개 이상)."""
        dof_names = list(articulation.dof_names)
        self._art = articulation
        self._joint_idx = {}
        self._displacement = {}
        for panel_path in self._panels:
            leaf = panel_path.rsplit("/", 1)[-1]
            joint_name = f"{leaf}_joint"
            if joint_name not in dof_names:
                print(f"  [Door] bind skip: '{joint_name}' DOF 없음 ({panel_path})")
                continue
            prim = self.stage.GetPrimAtPath(panel_path)
            attr = prim.GetAttribute("cabin:openX") if prim.IsValid() else None
            displacement = float(attr.Get()) if attr and attr.IsValid() and attr.Get() is not None else 0.0
            self._joint_idx[panel_path] = dof_names.index(joint_name)
            self._displacement[panel_path] = displacement
        self._bound = bool(self._joint_idx)
        if self._bound:
            print(f"  [Door] bound: {len(self._joint_idx)} panel(s) → door_joint "
                  f"{[ (p.rsplit('/',1)[-1], self._joint_idx[p], round(self._displacement[p],3)) for p in self._joint_idx ]}")
        return self._bound

    def _apply_progress_joints(self, progress: float):
        """패널별 door_joint 를 위치-설정(kinematic)으로 정확히 구동 + drive target 동기.
           cabin(_set_elevator_kinematic)과 동일: set_joint_positions 로 PhysX 상태를 직접
           덮어써 force-drive 추종오차(중앙 틈) 0, target 도 같은 값으로 둬 유지(다른 DOF 보존)."""
        panel_paths = list(self._joint_idx.keys())
        indices = [self._joint_idx[path] for path in panel_paths]
        targets = [progress * self._displacement[path] for path in panel_paths]
        # Isaac's partial set_joint_positions also replaces ALL position targets
        # with measured positions. Preserve the cabin trajectory and button springs.
        all_targets = self._art.get_applied_actions().joint_positions
        positions = all_targets.new_tensor([targets])
        all_targets[:, indices] = positions
        self._art.set_joint_positions(positions, joint_indices=indices)
        self._art.set_joint_position_targets(all_targets)

    # ─── Internal ───

    def _translate_op(self, prim):
        xformable = UsdGeom.Xformable(prim)
        for op in xformable.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                return op
        return None

    def _capture(self):
        """각 패널의 닫힘 X(authored translate X) + cabin:openX → 열림 X 를 1회 캡처."""
        for panel_path in self._panels:
            prim = self.stage.GetPrimAtPath(panel_path)
            if not prim.IsValid():
                continue
            op = self._translate_op(prim)
            if op is None:
                continue
            current = op.Get()
            base_x = float(current[0]) if current is not None else 0.0
            attr = prim.GetAttribute("cabin:openX")
            displacement = float(attr.Get()) if attr.IsValid() and attr.Get() is not None else 0.0
            self._closed_x[panel_path] = base_x
            self._open_x[panel_path] = base_x + displacement
        self._captured = True

    def _set_x(self, x_for_panel):
        """x_for_panel(panel_path) -> X 로 각 패널 translate X 갱신 (Y/Z 보존)."""
        for panel_path in self._panels:
            prim = self.stage.GetPrimAtPath(panel_path)
            if not prim.IsValid():
                continue
            op = self._translate_op(prim)
            if op is None:
                continue
            current = op.Get()
            y = float(current[1]) if current is not None else 0.0
            z = float(current[2]) if current is not None else 0.0
            op.Set(Gf.Vec3d(float(x_for_panel(panel_path)), y, z))

    # ─── Drive (kinematic translate) ───

    def _apply_progress(self, progress: float):
        """진행도 progress(0=닫힘,1=열림)로 모든 패널 적용.
           바인딩 시: door_joint 위치 목표 = progress×변위. 미바인딩 시: USD translate X 보간.
           패널마다 변위(openX)가 달라 동일 시간에 이동거리가 큰 패널이 더 빠르다(two-speed)."""
        if self._bound:
            self._apply_progress_joints(progress)
            return
        def x_for_panel(panel_path):
            closed_x = self._closed_x.get(panel_path, 0.0)
            open_x = self._open_x.get(panel_path, closed_x)
            return closed_x + progress * (open_x - closed_x)
        self._set_x(x_for_panel)

    # 즉시 스냅 (idle/reset 용)
    def close_all(self):
        if not self._captured:
            self._capture()
        self._progress = self._target = 0.0
        self._apply_progress(0.0)

    def open_all(self):
        if not self._captured:
            self._capture()
        self._progress = self._target = 1.0
        self._apply_progress(1.0)

    # 시간 구동 애니메이션 (TripController 가 매 step update)
    def begin_open(self):
        if not self._captured:
            self._capture()
        self._target = 1.0

    def begin_close(self):
        if not self._captured:
            self._capture()
        self._target = 0.0

    @property
    def progress(self) -> float:
        """현재 개폐 진행도(0=닫힘, 1=열림). landing 문 등 외부 미러용 read-only."""
        return self._progress

    def update(self, dt: float) -> bool:
        """진행도를 target 으로 한 step 전진시키고 적용.
           목표 도달 후에도 매 호출 위치를 재적용(cabin kinematic 이동 중 닫힘 유지) —
           단 상태 전이(True)는 '막 도달한' step 에만. 이미 도달/정지면 False."""
        if self._progress == self._target:
            self._apply_progress(self._progress)   # 재고정(드리프트/틈 방지)
            return False
        step = self._speed * dt
        if self._target > self._progress:
            self._progress = min(self._target, self._progress + step)
        else:
            self._progress = max(self._target, self._progress - step)
        self._apply_progress(self._progress)
        return self._progress == self._target
