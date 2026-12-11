"""ButtonController — 외부/내부 버튼 자동 탐색 + LED on/off.

Prim 명명 규약:
  외부: floor_<N>_(up|down)_btn
  내부: cabin_<key>_btn
  기호: <button>/.../body/symbol  (body 윗면 GeomSubset — LED 머티리얼 바인딩 대상, A2)
        (구 자산: <button>/symbol_decal — fallback 호환)
"""

import re
from pathlib import Path
from typing import Optional

from pxr import Sdf, UsdShade

from elevator_config import ElevatorConfig
from material_factory import bind_material, make_button_led_material, set_button_led_appearance
from prim_naming import floor_from_ancestors


_RE_HALL_BTN  = re.compile(r"^floor_(\w+?)_(up|down)_btn$")
_RE_CABIN_BTN = re.compile(r"^cabin_(\w+)_btn$")
# floor-비종속 generic 이름 (런타임 조립; floor 는 조상 scope 에서 파생)
_RE_GENERIC_HALL_BTN = re.compile(r"^(up|down)_btn$")


class ButtonController:

    ROLE_HALL_UP   = "hall_up"
    ROLE_HALL_DOWN = "hall_down"
    ROLE_CABIN     = "cabin"
    # press_joint 복원 스프링 감쇠비 (damping = stiffness × 이 값). make_cabin 빌드와 동일.
    PRESS_DAMPING_RATIO = 0.2
    # OFF는 발광하지 않는다. 심볼 가시성은 material_factory의 별도 반사 표면색이 담당.
    # ON은 self._led_glow(기본 5)로 발광한다.
    LED_OFF_GLOW = 0.0

    def __init__(self, stage, cfg: ElevatorConfig):
        self.stage = stage
        self.cfg = cfg
        self._hall_buttons: dict[tuple[str, str], str] = {}   # (floor, "up"/"down") -> path
        self._cabin_buttons: dict[str, str] = {}              # key -> path

        # [A] 버튼별 LED material(setup_led_materials 가 sim.reset 전 1회 생성+바인딩) + on/off 상태.
        # led_on/off 는 재바인딩 대신 이 material 의 scale(밝기)만 토글 → 시뮬 중 강체 물리 리셋 없음.
        self._led_materials: dict[str, UsdShade.Material] = {}
        self._led_on_state: dict[str, bool] = {}
        self._source_emission = {}
        self._appearance_adapters = {}
        # Hall LED texture는 ``<direction>_<style>.png`` 쌍에서 episode당 style 하나를 고른다.
        # material 자체는 최초 1회만 바인딩하고, 이후에는 캐시한 Tex.inputs:file만 갱신한다.
        self._hall_led_styles: dict[str, dict[str, Path]] = {}
        self._hall_led_style: Optional[str] = None
        self._initial_hall_led_style: Optional[str] = None
        self._hall_led_texture_inputs: dict[str, object] = {}
        # 버튼 LED 외관(발광색/세기/배경색) — resample_appearance 가 trip 마다 config 풀에서 추첨.
        # 기본값 = 기존 동작(흰 심볼·검정 배경·glow 5). DR off 면 이 값 유지.
        self._led_emissive_color = (1.0, 1.0, 1.0)
        self._led_glow = 5.0
        self._led_bg_color = (0.0, 0.0, 0.0)

        # ── 누름 감지 (B1) ──
        # 각 버튼 body prim 경로 캐시(button_key "role:key" -> body prim path).
        # make_*_button.py 가 body 를 PrismaticJoint+스프링으로 물리화 → 런타임에 body 의
        # local Y 변위로 press 판정. index_press_bodies() 로 discovery 이후 채운다.
        self._body_paths: dict[str, str] = {}
        self.press_depth = getattr(cfg, "press_depth", 0.002)
        threshold_ratio = getattr(cfg, "press_threshold_ratio", 0.6)
        release_ratio = getattr(cfg, "press_release_ratio", 0.3)
        self.press_threshold = self.press_depth * threshold_ratio
        self.press_release = self.press_depth * release_ratio
        self.press_stiffness = getattr(cfg, "press_stiffness", 200.0)   # N/m fallback
        self._stiffness: dict[str, float] = {}   # button_key -> 실제 joint 강성(bind 시 USD 읽기)
        # detect_presses 상태: 각 버튼의 평상시 local Y baseline + 현재 눌림 여부(엣지트리거용)
        self._rest_y: dict[str, float] = {}
        self._press_state: dict[str, bool] = {}
        # physics 기반 감지(bind_physics 후). USD local-Y 읽기는 fabric 런타임에서 갱신이 안 돼
        # 변위를 못 잡으므로, 시뮬에서는 body 의 physics world 포즈로 변위를 계산한다.
        # (USD 경로는 호스트 단위 테스트용 fallback 으로 유지.)
        self._physics_bound = False
        self._phys_view = None
        self._body_keys: list[str] = []
        self._rest_world = None      # [N,3] tensor (physics rest world pos)
        self._press_axes = None      # [N,3] tensor (각 body 의 local +Y world 방향)
        self._torch = None
        self._last_disp: dict[str, float] = {}   # 마지막 변위(m) — 진단/HUD용

    # ─── Discovery ───

    def try_register(self, name: str, path: str) -> bool:
        match = _RE_HALL_BTN.match(name)          # baked: floor_<N>_<dir>_btn
        if match:
            self.register_hall(match.group(1), match.group(2), path)
            return True
        match = _RE_CABIN_BTN.match(name)
        if match:
            self.register_cabin(match.group(1), path)
            return True
        match = _RE_GENERIC_HALL_BTN.match(name)  # 조립: <dir>_btn + 조상 floor scope
        if match:
            floor = floor_from_ancestors(path)
            if floor is not None:
                self.register_hall(floor, match.group(1), path)
                return True
        return False

    def register_hall(self, floor: str, direction: str, prim_path: str):
        self._hall_buttons[(floor, direction)] = prim_path
        role = self.ROLE_HALL_UP if direction == "up" else self.ROLE_HALL_DOWN
        self._index_button(f"{role}:{floor}", prim_path)   # 등록 시점 즉시 body 캐시(B1)

    def register_cabin(self, key: str, prim_path: str):
        self._cabin_buttons[key] = prim_path
        self._index_button(f"{self.ROLE_CABIN}:{key}", prim_path)

    def log_discovery(self):
        print(f"    hall_buttons : {sorted(self._hall_buttons.keys())}")
        print(f"    cabin_buttons: {sorted(self._cabin_buttons.keys())}")

    def list_buttons(self) -> dict[str, list[str]]:
        return {
            "hall_up":   sorted(f for (f, d) in self._hall_buttons if d == "up"),
            "hall_down": sorted(f for (f, d) in self._hall_buttons if d == "down"),
            "cabin":     sorted(self._cabin_buttons.keys()),
        }

    # ─── Path resolution ───

    def _resolve_prim(self, role: str, key: str) -> Optional[str]:
        if role == self.ROLE_HALL_UP:
            return self._hall_buttons.get((key, "up"))
        if role == self.ROLE_HALL_DOWN:
            return self._hall_buttons.get((key, "down"))
        if role == self.ROLE_CABIN:
            return self._cabin_buttons.get(key)
        return None

    def symbol_target_path(self, btn_prim_path: str) -> Optional[str]:
        """LED 기호 머티리얼을 바인딩할 대상 경로.
        우선순위: body 윗면 GeomSubset(<body>/symbol, A2) → 구 symbol_decal(fallback)
        → 버튼 prim 자체(최후 fallback). GeomSubset 에 직접 바인딩하면 윗면 면들만 발광."""
        body = self.body_path(btn_prim_path)
        if body:
            subset = f"{body}/symbol"
            if self.stage.GetPrimAtPath(subset).IsValid():
                return subset
        # 구 자산: symbol_decal
        legacy = self.decal_path(btn_prim_path)
        return legacy

    def decal_path(self, btn_prim_path: str) -> Optional[str]:
        """버튼 prim 아래에서 decal 자식 찾기. snake_case + 옛 PascalCase 호환."""
        from pxr import Usd
        btn_prim = self.stage.GetPrimAtPath(btn_prim_path)
        if not btn_prim.IsValid():
            return None
        # 1) 직속 자식: symbol_decal 또는 옛 SymbolDecal
        for child in btn_prim.GetChildren():
            if child.GetName() in ("symbol_decal", "SymbolDecal"):
                return str(child.GetPath())
        # 2) 재귀 자손: 동일 이름 찾기
        for descendant in Usd.PrimRange(btn_prim):
            if descendant == btn_prim:
                continue
            if descendant.GetName() in ("symbol_decal", "SymbolDecal"):
                return str(descendant.GetPath())
        # 3) fallback: 버튼 prim 자체 (Mesh 자손 전체에 바인딩될 수 있도록)
        return btn_prim_path

    # ─── Press body resolution (B1) ───

    def body_path(self, btn_prim_path: str) -> Optional[str]:
        """버튼 prim 아래에서 눌리는 'body' 자식 mesh 경로. decal_path 와 동일한 탐색 전략.
        make_*_button.py 가 `<button>/body` 로 생성. 조립 시 Xform wrapper 가 끼어도 재귀로 탐색."""
        from pxr import Usd
        btn_prim = self.stage.GetPrimAtPath(btn_prim_path)
        if not btn_prim.IsValid():
            return None
        # 1) 직속 자식 'body'
        for child in btn_prim.GetChildren():
            if child.GetName() == "body":
                return str(child.GetPath())
        # 2) 재귀 자손에서 'body'
        for descendant in Usd.PrimRange(btn_prim):
            if descendant == btn_prim:
                continue
            if descendant.GetName() == "body":
                return str(descendant.GetPath())
        return None

    def _index_button(self, button_key: str, prim_path: str):
        """단일 버튼의 body prim 을 찾아 캐시(없으면 건너뜀). 등록 시점에 증분 호출됨."""
        resolved = self.body_path(prim_path)
        if resolved:
            self._body_paths[button_key] = resolved

    def index_press_bodies(self) -> int:
        """등록된 모든 버튼(hall+cabin)의 body prim 경로를 일괄 재인덱싱(검증/복구용).

        등록 시 `_index_button` 으로 증분 캐시되므로 보통 불필요하나, 등록 후 USD 가 바뀌었거나
        캐시를 강제로 다시 만들 때 호출. Returns: 캐시된 body 개수.
        """
        self._body_paths.clear()
        for (floor, direction), prim_path in self._hall_buttons.items():
            role = self.ROLE_HALL_UP if direction == "up" else self.ROLE_HALL_DOWN
            self._index_button(f"{role}:{floor}", prim_path)
        for key, prim_path in self._cabin_buttons.items():
            self._index_button(f"{self.ROLE_CABIN}:{key}", prim_path)
        return len(self._body_paths)

    def body_path_for(self, role: str, key: str) -> Optional[str]:
        """(role, key) 의 캐시된 body prim 경로. index_press_bodies() 선행 필요."""
        return self._body_paths.get(f"{role}:{key}")

    def log_press_bodies(self):
        registered = len(self._hall_buttons) + len(self._cabin_buttons)
        print(f"    press_bodies : {len(self._body_paths)}/{registered} 물리화됨 "
              f"(threshold={self.press_threshold:.4f}m)")
        missing = registered - len(self._body_paths)
        if missing > 0:
            print(f"    [WARN] {missing} 개 버튼에 body prim 없음 — 누름 감지 불가")

    # ─── Runtime physics override (baked 자산 → config 값) ───

    def override_joint_physics(self) -> int:
        """자산에 baked 된 각 버튼 press_joint 의 이동한계·복원 스프링을 ElevatorConfig 값으로
        덮어쓴다 — '실질 제어는 config' 로 만드는 런타임 오버라이드.

        반드시 sim.reset() **전**(= 컨트롤러 생성 시점)에 호출. PhysX 는 reset 때 joint 의
        limit/DriveAPI 를 USD 에서 파싱하므로, 그 전에 런타임 스테이지의 attr 을 바꿔두면 config
        값이 실제 물리에 반영된다. override 는 런타임 스테이지(root 레이어)에만 저작되므로
        **baked 자산 파일(circle_btn.usda 등)은 건드리지 않는다**(레퍼런스보다 강한 레이어가 이김).

          press_depth     → press_joint LowerLimit(=−깊이)   (실제 눌림 이동한계, 감지 임계와 일치)
          press_stiffness → press_joint DriveAPI("linear") Stiffness (복원 스프링 + 힘 계산)
                            damping 은 동일 비율(PRESS_DAMPING_RATIO)로 재계산해 감쇠 유지.

        발광 Min(press_threshold_ratio)은 순수 감지값이라 config 로 이미 즉시 반영(여기서 불필요).
        Returns: 패치한 press_joint 수.
        """
        from pxr import UsdPhysics

        lower_limit = -float(self.press_depth)
        stiffness = float(self.press_stiffness)
        damping = stiffness * self.PRESS_DAMPING_RATIO
        patched = 0
        for body_path in self._body_paths.values():
            body_prim = self.stage.GetPrimAtPath(body_path)
            if not body_prim.IsValid():
                continue
            joint_path = body_prim.GetParent().GetPath().AppendChild("press_joint")
            joint_prim = self.stage.GetPrimAtPath(joint_path)
            if not joint_prim.IsValid():
                continue
            UsdPhysics.PrismaticJoint(joint_prim).CreateLowerLimitAttr(lower_limit)
            drive = UsdPhysics.DriveAPI.Apply(joint_prim, "linear")   # 멱등 — 있으면 그대로
            drive.CreateStiffnessAttr(stiffness)
            drive.CreateDampingAttr(damping)
            patched += 1
        return patched

    def override_body_mass(self, mass: float) -> int:
        """모든 버튼 body 질량(kg)을 런타임 값으로 통일 — baked(hall 0.02 / cabin 0.5) override.

        같은 pusher 로 hall·cabin 이 일관되게 눌리게 한다(질량이 접촉 응답성을 좌우). press force
        readout(=강성×변위)은 질량 무관이라 데이터 의미는 불변. 반드시 sim.reset() 전 호출
        (PhysX 가 reset 때 MassAPI 파싱; override_joint_physics 와 동일 타이밍). 반환: 패치 수.
        """
        from pxr import UsdPhysics

        patched = 0
        for body_path in self._body_paths.values():
            body_prim = self.stage.GetPrimAtPath(body_path)
            if not body_prim.IsValid():
                continue
            UsdPhysics.MassAPI.Apply(body_prim).CreateMassAttr(float(mass))
            patched += 1
        return patched

    def override_body_friction(self, friction: float,
                               material_path: str = "/World/ButtonLowFrictionMaterial") -> int:
        """버튼 body 콜라이더에 **저마찰 physics material** 을 런타임 바인딩 — 로봇 손가락이 버튼 면을
        '잡아(stiction) 끌고 도는'(자석처럼 붙는) 접선 접촉을 끊는다. 누름은 **법선력**(축 방향)이라
        마찰과 무관 → press(≈5.6N·변위) 불변; 사라지는 건 접선(끌림/회전)뿐. frictionCombineMode
        ='min' 으로 손가락 마찰과 무관하게 **낮은 값이 이기게** 한다(버튼만 미끄럽게 해도 충분).
        반드시 sim.reset() 전 호출(PhysX 가 reset 때 머티리얼 바인딩 파싱). 반환: 바인딩 수.

        ※ 회전을 inertia(누름까지 뻑뻑)/angularDamping(끌림엔 무력)으로 잡으려던 시도와 달리,
          '손에 붙어 끌려가는' 증상의 실제 원인(접촉 마찰)을 직접 끊는 축."""
        from pxr import UsdShade, UsdPhysics, PhysxSchema

        material = UsdShade.Material.Define(self.stage, material_path)        # 멱등
        material_prim = material.GetPrim()
        phys_mat = UsdPhysics.MaterialAPI.Apply(material_prim)
        phys_mat.CreateStaticFrictionAttr(float(friction))
        phys_mat.CreateDynamicFrictionAttr(float(friction))
        phys_mat.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(material_prim).CreateFrictionCombineModeAttr("min")

        patched = 0
        for body_path in self._body_paths.values():
            body_prim = self.stage.GetPrimAtPath(body_path)
            if not body_prim.IsValid():
                continue
            binding = UsdShade.MaterialBindingAPI.Apply(body_prim)
            binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
            patched += 1
        return patched

    # ─── Press polling (B1-2) ───

    def _body_local_y(self, body_prim_path: str) -> Optional[float]:
        """body prim 의 현재 local 변환에서 Y 성분(부모=버튼 root 기준).
        축이 local Y 라 버튼의 world 배치(hall +Y / cabin −Y·−X)와 무관하게 변위를 잡는다.
        PhysX 가 강체 포즈를 prim 에 write-back 하면 이 값이 매 step 갱신된다."""
        from pxr import UsdGeom
        prim = self.stage.GetPrimAtPath(body_prim_path)
        if not prim.IsValid():
            return None
        local_xform = UsdGeom.Xformable(prim).GetLocalTransformation()
        return local_xform.ExtractTranslation()[1]

    def prime_rest(self):
        """USD fallback 용 baseline 캡처(호스트 단위 테스트). 시뮬에서는 bind_physics 사용."""
        self._rest_y.clear()
        self._press_state.clear()
        for button_key, body_path in self._body_paths.items():
            rest = self._body_local_y(body_path)
            if rest is not None:
                self._rest_y[button_key] = rest

    def bind_physics(self) -> int:
        """sim.reset() 후 1회 호출. 모든 버튼 body 를 physics view(RigidPrim)로 감싸고
        rest world 포즈 + press 축(world)을 기록한다. 이후 detect_presses 는 USD 대신
        physics 포즈로 변위를 계산 → fabric 환경에서도 동작. Returns: 바인딩된 body 수.

        축은 body 의 회전(prismatic 이라 불변)에서 구하므로 USD 읽기로 충분하고, 위치는
        physics 에서 읽는다(USD 위치는 fabric 에서 갱신 안 됨)."""
        from isaacsim.core.prims import RigidPrim
        import torch
        from pxr import Usd, UsdGeom, UsdPhysics, Gf

        self._body_keys = list(self._body_paths.keys())
        paths = [self._body_paths[key] for key in self._body_keys]
        if not paths:
            return 0
        self._phys_view = RigidPrim(paths)
        positions = self._phys_view.get_world_poses()[0]              # [N,3]
        self._rest_world = positions.clone()
        axes = []
        for idx, path in enumerate(paths):
            prim = self.stage.GetPrimAtPath(path)
            world_xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default())
            axis = world_xform.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0)).GetNormalized()
            axes.append([axis[0], axis[1], axis[2]])
            # 실제 복원 스프링 강성을 joint(press_joint) 의 linear DriveAPI 에서 읽어 둔다
            # (누른 힘 = 강성×변위). 못 읽으면 cfg fallback.
            joint_prim = self.stage.GetPrimAtPath(prim.GetParent().GetPath().AppendChild("press_joint"))
            stiffness = self.press_stiffness
            if joint_prim.IsValid():
                drive = UsdPhysics.DriveAPI.Get(joint_prim, "linear")
                value = drive.GetStiffnessAttr().Get() if drive else None
                if value:
                    stiffness = float(value)
            self._stiffness[self._body_keys[idx]] = stiffness
        self._press_axes = torch.tensor(axes, dtype=positions.dtype, device=positions.device)
        self._torch = torch
        self._press_state.clear()
        self._physics_bound = True
        return len(paths)

    def _current_displacements(self) -> dict[str, float]:
        """각 버튼의 현재 눌림 변위(m, 누르면 양수). physics 바인딩되면 physics 포즈로,
        아니면 USD local Y(호스트 fallback)로 계산. 결과는 _last_disp 에 캐시."""
        if self._physics_bound:
            torch = self._torch
            positions = self._phys_view.get_world_poses()[0]         # [N,3]
            # 눌림 = press 축 반대로 이동 → dot(rest - cur, axis) 가 양수.
            disp = torch.sum((self._rest_world - positions) * self._press_axes, dim=1)
            # GPU→CPU 전송은 step 당 1회만(요소별 float() 은 매번 동기화 → 끊김 유발).
            disp_values = disp.cpu().tolist()
            result = {key: disp_values[idx] for idx, key in enumerate(self._body_keys)}
            self._last_disp = result
            return result
        # USD fallback (호스트 단위 테스트)
        result: dict[str, float] = {}
        for button_key, body_path in self._body_paths.items():
            current_y = self._body_local_y(body_path)
            if current_y is None:
                continue
            rest_y = self._rest_y.get(button_key)
            if rest_y is None:
                self._rest_y[button_key] = current_y   # lazy baseline
                continue
            result[button_key] = rest_y - current_y
        self._last_disp = result
        return result

    def poll_displacements(self) -> None:
        """변위 캐시(_last_disp)만 재측정해 갱신 — 엣지 소비 없는 읽기 전용(detect_presses 와 무관).
        FSM 이 detect_presses 를 호출하지 않는 상태(SUMMON_ANIM/TRAVEL_MOVE 등)에서도
        HUD·진단이 실시간 변위를 보도록 러너가 매 step 호출한다."""
        self._current_displacements()

    def displacement(self, role: str, key: str) -> Optional[float]:
        """마지막 detect_presses 기준 변위(m). 진단/HUD용."""
        return self._last_disp.get(f"{role}:{key}")

    def force(self, role: str, key: str) -> Optional[float]:
        """버튼이 받는 힘(N) = 복원 스프링 강성 × 변위(m). 평형 상태에서 손가락이 가하는 힘과 같다.
        (스프링 모델 기준. 댐핑/관성은 정지 시 무시 가능. 실제 접촉력은 PhysX contact 로 따로 측정 가능.)"""
        button_key = f"{role}:{key}"
        disp = self._last_disp.get(button_key)
        if disp is None:
            return None
        stiffness = self._stiffness.get(button_key, self.press_stiffness)
        return stiffness * disp

    def detect_presses(self) -> list[tuple[str, str]]:
        """매 step 호출. body 변위가 press 임계를 넘는 '눌림 시작' 순간만 (role, key) 로 반환.

        - 엣지트리거: not-pressed → pressed 전이에서만 이벤트(누르고 있는 동안 1회).
        - 히스테리시스: press_threshold 이상에서 눌림 인정, press_release 이하로 복귀해야 해제.
        """
        events: list[tuple[str, str]] = []
        for button_key, displacement in self._current_displacements().items():
            pressed = self._press_state.get(button_key, False)
            if not pressed and displacement >= self.press_threshold:
                self._press_state[button_key] = True
                role, key = button_key.split(":", 1)
                events.append((role, key))
            elif pressed and displacement <= self.press_release:
                self._press_state[button_key] = False
        return events

    def detect_and_light(self) -> list[tuple[str, str]]:
        """편의: `detect_presses()` + 감지된 버튼 LED on. 반환 = 감지된 press 이벤트.

        `detect_presses()` 는 부수효과 없는 순수 함수로 두고(오케스트레이터가 LED 점등/소등
        수명을 FSM 으로 직접 관리), LED 수명 관리가 없는 단순 검증(L3)·standalone 루프용으로
        이 래퍼를 제공한다."""
        events = self.detect_presses()
        for role, key in events:
            self.led_on(role, key)
        return events

    # ─── LED texture path ───

    @staticmethod
    def _styles_in(directory: Path, direction: str) -> dict[str, Path]:
        """``<direction>_<style>.png`` 파일을 ``style -> path``로 정규화한다."""
        prefix = f"{direction}_"
        styles: dict[str, Path] = {}
        for path in sorted(directory.glob(f"{prefix}*.png")):
            if not path.is_file():
                continue
            style = path.stem[len(prefix):]
            if style:
                styles[style] = path
        return styles

    def _discover_hall_led_styles(self) -> dict[str, dict[str, Path]]:
        """up/down 양쪽에 같은 suffix로 존재하는 hall LED style만 반환한다."""
        root = Path(self.cfg.symbol_dir) / "outside_btn"
        by_direction = {
            direction: self._styles_in(root / direction / "basic", direction)
            for direction in ("up", "down")
        }
        up_styles = set(by_direction["up"])
        down_styles = set(by_direction["down"])
        common_styles = sorted(up_styles & down_styles)

        missing_down = sorted(up_styles - down_styles)
        missing_up = sorted(down_styles - up_styles)
        if missing_down or missing_up:
            print("    hall_led_styles: 비대칭 후보 제외 "
                  f"(missing_down={missing_down}, missing_up={missing_up})")

        styles = {
            style: {
                "up": by_direction["up"][style],
                "down": by_direction["down"][style],
            }
            for style in common_styles
        }
        if self._hall_buttons and not styles:
            raise FileNotFoundError(
                "hall button LED texture pair가 없습니다: "
                f"{root}/up/basic/up_<style>.png + "
                f"{root}/down/basic/down_<style>.png"
            )
        return styles

    def _prepare_hall_led_styles(self):
        """Hall style 후보와 deterministic 초기 style을 최초 1회 확정한다."""
        if self._hall_led_styles:
            return
        self._hall_led_styles = self._discover_hall_led_styles()
        if not self._hall_led_styles:
            return
        initial_style = next(iter(self._hall_led_styles))
        self._hall_led_style = initial_style
        self._initial_hall_led_style = initial_style

    @staticmethod
    def _hall_direction(button_key: str) -> Optional[str]:
        role = button_key.split(":", 1)[0]
        if role == ButtonController.ROLE_HALL_UP:
            return "up"
        if role == ButtonController.ROLE_HALL_DOWN:
            return "down"
        return None

    def _set_hall_led_style(self, style: str):
        """바인딩을 건드리지 않고 모든 hall material의 texture file만 교체한다."""
        if style not in self._hall_led_styles:
            raise ValueError(
                f"unknown hall LED style {style!r}; "
                f"available={sorted(self._hall_led_styles)}"
            )
        self._hall_led_style = style
        paths = self._hall_led_styles[style]
        for button_key, texture_input in self._hall_led_texture_inputs.items():
            direction = self._hall_direction(button_key)
            if direction is not None:
                texture_input.Set(Sdf.AssetPath(str(paths[direction])))
                material = self._led_materials.get(button_key)
                if material is not None:
                    base_texture = UsdShade.Shader.Get(
                        self.stage, material.GetPrim().GetPath().AppendChild("BaseTex"))
                    if base_texture:
                        base_texture.GetInput("file").Set(Sdf.AssetPath(str(paths[direction])))

    def _led_texture(self, button_key: str) -> str:
        """버튼 키에 맞는 LED 텍스처 경로.
        cabin 층 버튼 → inside_btn/<floor>/basic/floor_<floor>.png
        cabin 특수    → inside_btn/<key>/basic/<key>.png  (예: open/close)
        hall 버튼     → outside_btn/<direction>/basic/<direction>_<style>.png
        """
        symbol_dir = self.cfg.symbol_dir
        role, key = button_key.split(":", 1)
        if role == self.ROLE_CABIN:
            if key.isdigit() or re.match(r"^B\d+$", key) or key in ('M1', 'P'):
                return f"{symbol_dir}/inside_btn/{key}/basic/floor_{key}.png"
            if key in ('open', 'close'):
                return f"{symbol_dir}/inside_btn/{key}/basic/door_{key}.png"
            return f"{symbol_dir}/inside_btn/{key}/basic/{key}.png"
        direction = self._hall_direction(button_key)
        if direction is None:
            raise ValueError(f"unknown button role: {role!r}")
        self._prepare_hall_led_styles()
        if self._hall_led_style is None:
            raise FileNotFoundError("hall button LED texture pair가 없습니다")
        return str(self._hall_led_styles[self._hall_led_style][direction])

    def resample_appearance(self, rng=None):
        """trip(에피소드)별 LED 외관 도메인 랜덤화 — config 풀/범위에서 발광색·세기·배경색 추첨.

        [A] 머티리얼 재생성/재바인딩 없이, 이미 바인딩된 버튼들의 셰이더 입력(file/scale/bias)만
        다시 적용한다(각 버튼의 on/off 상태 유지). cfg.randomize_led_appearance 가 False 면 무시."""
        import random
        if getattr(self.cfg, 'appearance_policy', None) is not None:
            return
        if not getattr(self.cfg, "randomize_led_appearance", False):
            return
        chooser = rng or random
        if self._hall_led_styles:
            self._set_hall_led_style(chooser.choice(sorted(self._hall_led_styles)))
        self._led_emissive_color = tuple(chooser.choice(self.cfg.led_color_pool))
        self._led_bg_color = tuple(chooser.choice(self.cfg.led_bg_color_pool))
        self._led_glow = float(chooser.uniform(*self.cfg.led_glow_range))
        for button_key, is_on in self._led_on_state.items():
            self._apply_led(button_key, is_on)   # 새 색/세기로 재적용(재바인딩 X)
        if self._hall_led_style is not None:
            print(f"    hall_led_style: {self._hall_led_style}")

    def setup_led_materials(self):
        """[A] sim.reset() 전에 1회 호출. 모든 버튼 심볼에 LED material 을 생성+바인딩하고 OFF(라벨 dim)
        로 둔다(반사 심볼만 표시). 이후 led_on/off 는 재바인딩 없이 발광 scale만 바꾼다 → 시뮬 중 강체
        물리 리셋(버튼 튕김 → pusher 삼킴)이 사라진다. 텍스처 파일이 없는 버튼은 건너뜀(원본 유지)."""
        import os
        preserve = getattr(self.cfg, 'preserve_source_appearance', False)
        self._prepare_hall_led_styles()
        targets = []
        for (floor, direction), prim_path in self._hall_buttons.items():
            role = self.ROLE_HALL_UP if direction == "up" else self.ROLE_HALL_DOWN
            targets.append((f"{role}:{floor}", prim_path))
        for key, prim_path in self._cabin_buttons.items():
            targets.append((f"{self.ROLE_CABIN}:{key}", prim_path))

        bound = 0
        for button_key, prim_path in targets:
            policy = getattr(self.cfg, 'appearance_policy', None)
            channel = 'cabin_buttons' if button_key.startswith('cabin:') else 'hall_buttons'
            keep_key = policy is not None and channel == 'cabin_buttons' and button_key.split(':',1)[1] in policy.channel(channel).get('original_keys', [])
            if policy is not None and policy.channel(channel)['mode'] != 'original' and not keep_key:
                continue  # collector prepares the opt-in adapter before sim.reset
            symbol_path = self.symbol_target_path(prim_path)
            if not symbol_path:
                continue
            # Authored paired maps (e.g. Robotis gray cap with glyph + rim light).
            # Active randomized channels were handed to the collector above.
            prim = self.stage.GetPrimAtPath(prim_path)
            base_map = prim.GetAttribute("button:baseTexture").Get()
            emission_map = prim.GetAttribute("button:emissionTexture").Get()
            if base_map is not None or emission_map is not None:
                from button_appearance import ButtonAppearance
                paths = []
                for label, asset in (("base", base_map), ("emission", emission_map)):
                    path = getattr(asset, "resolvedPath", "") or getattr(asset, "path", "")
                    if not path or not Path(path).is_file():
                        raise FileNotFoundError(f"{prim_path}: missing button {label} texture: {asset}")
                    paths.append(str(Path(path).resolve()))
                safe_key = button_key.replace(':', '_')
                adapter = ButtonAppearance(
                    self.stage, symbol_path, f'{self.cfg.env_prefix}/Looks/_BtnLED_{safe_key}', '/')
                adapter.apply(dict(base={'path': paths[0]}, emission={'path': paths[1]},
                                   legacy=False, led=[1., 1., 1.], metallic=0.25, roughness=0.55))
                self._appearance_adapters[button_key] = adapter
                self._led_materials[button_key] = adapter.material
                self._led_on_state[button_key] = False
                bound += 1
                continue
            if preserve:
                from source_appearance import clone_bound_material, SourceEmission
                safe_key = button_key.replace(':', '_')
                material = clone_bound_material(
                    self.stage, symbol_path, f'{self.cfg.env_prefix}/Looks/_SourceLED_{safe_key}')
                if material:
                    self._led_materials[button_key] = material
                    self._led_on_state[button_key] = False
                    self._source_emission[button_key] = SourceEmission(material)
                    bound += 1
                    continue
                # Unbound source symbol is a dynamic display slot, not an authored finish.
                print(f'    [source appearance] unbound symbol uses dynamic LED: {symbol_path}')
            texture_path = self._led_texture(button_key)
            if not os.path.exists(texture_path):
                continue   # 텍스처 없는 버튼(일부 특수키)은 LED material 안 입힘
            safe_key = button_key.replace(":", "_")
            material_path = f"{self.cfg.env_prefix}/Looks/_BtnLED_{safe_key}"
            material = make_button_led_material(
                self.stage, material_path, texture_path,
                emissive_color=self._led_emissive_color,
                glow=self.LED_OFF_GLOW, bg_color=(0.0, 0.0, 0.0))   # 초기 OFF(라벨 dim)
            bind_material(self.stage, symbol_path, material)
            self._led_materials[button_key] = material
            self._led_on_state[button_key] = False
            direction = self._hall_direction(button_key)
            if direction is not None:
                texture_shader = UsdShade.Shader.Get(
                    self.stage, material.GetPrim().GetPath().AppendChild("Tex"))
                if texture_shader:
                    texture_input = texture_shader.GetInput("file")
                    if texture_input:
                        self._hall_led_texture_inputs[button_key] = texture_input
            bound += 1
        if self._hall_led_styles:
            print(f"    hall_led_styles: {sorted(self._hall_led_styles)} "
                  f"(initial={self._initial_hall_led_style})")
        print(f"    led_materials: {bound}/{len(targets)} 바인딩(셋업 1회; 런타임은 scale 토글)")

    def _apply_led(self, button_key: str, on: bool):
        """[A] 버튼 LED on/off — 바인딩된 material 의 scale(밝기)·bias(배경)만 갱신(재바인딩 X)."""
        material = self._led_materials.get(button_key)
        if material is None:
            return
        self._led_on_state[button_key] = on
        if button_key in self._appearance_adapters:
            self._appearance_adapters[button_key].set(on)
            return
        if button_key in self._source_emission:
            self._source_emission[button_key].set(on)
            return
        glow = self._led_glow if on else self.LED_OFF_GLOW
        bg_color = self._led_bg_color if on else (0.0, 0.0, 0.0)
        set_button_led_appearance(self.stage, material,
                                  emissive_color=self._led_emissive_color,
                                  glow=glow, bg_color=bg_color)

    # ─── LED public API ───

    def led_on(self, role: str, key: str):
        """role: 'hall_up' | 'hall_down' | 'cabin',  key: floor 또는 cabin 특수키.
        [A] 바인딩된 LED material 의 scale 을 발광 세기로 올려 점등(재바인딩 없음 → 물리 안정)."""
        self._apply_led(f"{role}:{key}", on=True)

    def led_off(self, role: str, key: str):
        """[A] LED material 의 scale 을 LED_OFF_GLOW 로 낮춰 소등(라벨은 어둑하게 보임; 재바인딩 없음)."""
        self._apply_led(f"{role}:{key}", on=False)

    def all_off(self):
        for button_key in self._led_materials:
            self._apply_led(button_key, on=False)

    def reset_led_appearance(self):
        """[A] LED 외관을 생성 기본값(흰 심볼·검정 배경·기본 glow)으로 되돌리고 전부 소등.
        에피소드 재시작용 — all_off만으로는 다음 점등에 쓸 직전 trip 색이 남는다.
        기본색으로 리셋해 fresh __init__
        외관을 복원한다(다음 trip 의 resample 이 다시 랜덤화). Hall texture도 초기 style로
        되돌려 직전 episode의 심볼이 남지 않게 한다."""
        if getattr(self.cfg, 'appearance_policy', None) is not None:
            self.all_off()
            return
        self._led_emissive_color = (1.0, 1.0, 1.0)
        self._led_glow = 5.0
        self._led_bg_color = (0.0, 0.0, 0.0)
        if self._initial_hall_led_style is not None:
            self._set_hall_led_style(self._initial_hall_led_style)
        self.all_off()
