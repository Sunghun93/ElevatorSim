"""CabinController — continuous vertical trajectory with explicit reset placement.

책임(단일):
  - cabin 루트 prim 탐색 ({env_prefix}/cabin — build_elevator 가 고정 배치하는 리터럴)
  - cabin 의 translate Z 액추에이션 (X/Y 보존)
  - TrapezoidalProfile 로 z_from→z_to 사다리꼴 이동

모션 '플랜(어떻게)'은 본 컨트롤러가 소유하고, '언제 어디로(트립 흐름)'는
TripController 가 지시한다. 인디케이터 동기는 TripController 가 current_z() 로 수행.
"""

from pxr import Gf, UsdGeom

from elevator_config import ElevatorConfig
from motion_profile import TrapezoidalProfile


# build_elevator.build_top_assembly 가 cabin 을 referencing 하는 prim 이름 (E1).
CABIN_PRIM_NAME = "cabin"

# cabin 수직 이동 articulation 관절 이름 (make_cabin._prismatic_z_drive, A1).
ELEVATOR_JOINT_NAME = "elevator_joint"


class CabinController:

    def __init__(self, stage, cfg: ElevatorConfig):
        self.stage = stage
        self.cfg = cfg
        self._root_path = f"{cfg.env_prefix}/{CABIN_PRIM_NAME}"
        self._x = 0.0
        self._y = 0.0
        self._z = 0.0
        self._profile = None
        self._z0 = 0.0
        self._dir = 1.0
        self._elapsed = 0.0
        self._moving = False
        # ─ articulation bind (A4) ─ 미바인딩이면 레거시 USD translate 경로 사용.
        self._art = None
        self._bound = False
        self._idx_elev = None
        self._rest_z = 0.0

    # ─── Discovery: cabin 루트 탐색 ───

    def discover(self) -> bool:
        """env_prefix 직속 자식에서 cabin 루트 prim 을 찾는다.
           현재 파이프라인: 'cabin' / 레거시: '<...>_cabin' 모두 지원.
           못 찾으면 기본값({env_prefix}/cabin) 유지. 찾은 경로를 로그로 출력."""
        env = self.stage.GetPrimAtPath(self.cfg.env_prefix)
        exact = None
        suffix = None
        if env.IsValid():
            for child in env.GetChildren():
                name = child.GetName()
                if name == CABIN_PRIM_NAME:
                    exact = str(child.GetPath())
                elif name.endswith("_" + CABIN_PRIM_NAME):
                    suffix = suffix or str(child.GetPath())
        found = exact or suffix
        if found:
            self._root_path = found
            print(f"  [Cabin] root: {self._root_path}")
            return True
        print(f"  [Cabin] root NOT found under {self.cfg.env_prefix} "
              f"(fallback: {self._root_path})")
        return False

    # ─── Articulation bind (A4) ───

    def bind(self, articulation) -> bool:
        """공유 articulation 핸들을 받아 elevator_joint DOF 와 rest 기준 Z 를 확보한다.
        bind 후 _apply_z/current_z 는 USD translate 대신 관절 위치 목표/조회를 사용.
        articulation: isaacsim.core.prims.Articulation (이미 initialize() 된 상태).
        반환: bind 성공 여부(실패 시 레거시 USD 경로 유지)."""
        dof_names = list(articulation.dof_names)
        if ELEVATOR_JOINT_NAME not in dof_names:
            print(f"  [Cabin] bind 실패: '{ELEVATOR_JOINT_NAME}' DOF 없음 (dof={dof_names})")
            return False
        self._art = articulation
        self._idx_elev = dof_names.index(ELEVATOR_JOINT_NAME)
        # rest 기준 Z = cabin 루트의 authored 월드 Z (joint 위치 0 에 대응). 기본 base_z(0).
        cabin_prim = self.stage.GetPrimAtPath(self._root_path)
        if cabin_prim.IsValid():
            world_transform = UsdGeom.XformCache().GetLocalToWorldTransform(cabin_prim)
            self._rest_z = float(world_transform.ExtractTranslation()[2])
        self._bound = True
        print(f"  [Cabin] bound: elevator DOF idx={self._idx_elev}, rest_z={self._rest_z:.3f}")
        return True

    def override_joint_limits(self, lower: float, upper: float) -> bool:
        """elevator_joint 의 Lower/UpperLimit 를 런타임 스테이지에 override (sim.reset() 전).
        다층 압축 슬롯 스택 전체를 cabin 이 주행하도록 보장 — baked 한계(빌드 building 기준)가
        압축 스택과 안 맞아도 무관. discover() 로 _root_path 확정 후 setup 에서 1회 호출.
        baked 자산 파일은 불변(런타임 스테이지에만 override 저작)."""
        from pxr import UsdPhysics

        joint_path = f"{self._root_path}/{ELEVATOR_JOINT_NAME}"
        joint_prim = self.stage.GetPrimAtPath(joint_path)
        if not joint_prim.IsValid():
            print(f"  [Cabin] override_joint_limits 실패: '{joint_path}' 없음")
            return False
        joint = UsdPhysics.PrismaticJoint(joint_prim)
        joint.CreateLowerLimitAttr(float(lower))
        joint.CreateUpperLimitAttr(float(upper))
        print(f"  [Cabin] elevator_joint limits ← [{lower:.2f}, {upper:.2f}] m")
        return True

    def override_world_limits(self, lower: float, upper: float) -> bool:
        """Convert world-Z travel bounds to the joint's authored rest frame."""
        prim = self.stage.GetPrimAtPath(self._root_path)
        if not prim.IsValid():
            raise ValueError(f'Missing cabin root: {self._root_path}')
        rest_z = float(UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()[2])
        return self.override_joint_limits(lower - rest_z, upper - rest_z)

    def _set_elevator_kinematic(self, joint_position: float):
        """Place/reset only the elevator DOF, preserving every other drive target.

        Normal travel uses _set_motion_target instead. The older pose-per-step
        workaround masked shaft collisions and caused passenger contact impacts.
        """
        import torch
        positions = torch.tensor([[float(joint_position)]], dtype=torch.float32)
        action = self._art.get_applied_actions()
        position_targets = action.joint_positions
        velocity_targets = action.joint_velocities
        position_targets[:, self._idx_elev] = float(joint_position)
        velocity_targets[:, self._idx_elev] = 0.0
        self._art.set_joint_positions(positions, joint_indices=[self._idx_elev])
        zeros = torch.zeros_like(positions)
        self._art.set_joint_velocities(zeros, joint_indices=[self._idx_elev])
        self._art.set_joint_position_targets(position_targets)
        self._art.set_joint_velocity_targets(velocity_targets)

    def _set_motion_target(self, z: float, velocity: float):
        """Continuous PD trajectory: preserve physical floor/passenger velocities.

        Runtime shaft clearance must be established before physics starts. Direct
        position writes are reserved for reset; they hide shaft intersections and
        make moving-floor contact behave like repeated impacts.
        """
        if not self._bound:
            self._apply_z(z)
            return
        import torch
        self._art.set_joint_position_targets(
            torch.tensor([[float(z)-self._rest_z]], dtype=torch.float32), joint_indices=[self._idx_elev])
        self._art.set_joint_velocity_targets(
            torch.tensor([[float(velocity)]], dtype=torch.float32), joint_indices=[self._idx_elev])
        self._z = float(z)

    # ─── Internal: translate op 액세스 ───

    def _translate_op(self):
        prim = self.stage.GetPrimAtPath(self._root_path)
        if not prim.IsValid():
            return None
        xformable = UsdGeom.Xformable(prim)
        for op in xformable.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                return op
        return xformable.AddTranslateOp()

    def _apply_z(self, z: float):
        # 초기 배치/구간 시작에만 직접 위치를 설정한다. 운행 중에는 drive 목표를 사용한다.
        if self._bound:
            self._set_elevator_kinematic(float(z) - self._rest_z)
            self._z = float(z)
            return
        # 레거시(미바인딩): USD translate (호스트/구파이프라인 호환).
        op = self._translate_op()
        if op is None:
            return
        current = op.Get()
        if current is not None:
            self._x, self._y = current[0], current[1]
        op.Set(Gf.Vec3d(self._x, self._y, float(z)))
        self._z = float(z)

    # ─── Public ───

    def reset(self, z: float):
        """이동 없이 절대 높이 z 로 즉시 배치.
        바인딩 시: 관절 위치를 즉시 설정(드라이브 목표만 주면 서서히 이동하므로 '즉시'가 깨짐).
        미바인딩 시: USD translate 직접 설정."""
        self._apply_z(z)
        self._moving = False
        self._profile = None

    def start_move(self, z_from: float, z_to: float):
        """z_from 에 놓고 z_to 까지 사다리꼴 이동 시작."""
        self._apply_z(z_from)
        dist = abs(z_to - z_from)
        self._dir = 1.0 if z_to >= z_from else -1.0
        self._z0 = z_from
        self._profile = TrapezoidalProfile(dist, self.cfg.max_speed, self.cfg.accel)
        self._elapsed = 0.0
        self._moving = dist > 1e-9
        if not self._moving:
            self._apply_z(z_to)

    def update(self, dt: float) -> bool:
        """매 frame 진행. 도착(또는 비이동 상태)이면 True."""
        if not self._moving:
            return True
        self._elapsed += dt
        finished = self._profile.done(self._elapsed)
        traveled = self._profile.distance if finished else self._profile.position(self._elapsed)
        target = self._z0 + self._dir * traveled
        velocity = (target-self._z)/dt if not finished and dt > 0 else 0.0
        self._set_motion_target(target, velocity)
        if finished:
            if abs(self.current_z()-target) > .003:
                return False  # Do not open at the wrong landing if travel is obstructed.
            self._moving = False
            return True
        return False

    def current_z(self) -> float:
        # 바인딩 시: 실제 관절 위치 기반 월드 Z(드라이브 추종 결과 반영).
        if self._bound:
            joint_pos = float(self._art.get_joint_positions()[0, self._idx_elev])
            return self._rest_z + joint_pos
        return self._z
