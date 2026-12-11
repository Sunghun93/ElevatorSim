"""HallLanternController — 외부 lantern 자동 탐색 + 점등/소등.

Prim 명명 규약: floor_<N>_(up|down)_lantern
  점등 대상은 lantern USD 내부의 방향별 lens prim 이다 (위 이름). 탐색은 stage 전체
  traverse + 이름 매칭이라 wrapper Xform 이 아닌 lens prim 을 직접 잡는다.

점등 메커니즘:
  lens 에 바인딩된 material 의 surface shader emissiveColor 를 구동한다.
  (lens 는 bound material 을 가지므로 primvars:displayColor 는 렌더에 반영되지 않음.)
  on  → 점등색 emissive, off → 원래 값(기본 0,0,0) 복원.
  점등색은 빌더가 lens prim 에 baked 한 `lantern:onColor`(= selection.hall_lantern_color
  → color_options 해석값)를 우선 사용하고, 없으면 방향 기본색(up=green, down=red).
"""

import re

from pxr import Gf, Sdf, UsdShade

from elevator_config import ElevatorConfig
from prim_naming import floor_from_ancestors, parent_name


_RE_HALL_LANTERN = re.compile(r"^floor_(\w+?)_(up|down)_lantern$")
# floor-비종속 lens 이름 (lantern 빌더가 generic 으로 author; floor 는 부모 wrapper
# `floor_<N>_lantern`(baked) 또는 조상 `floor_<N>` scope(조립)에서 파생)
_RE_GENERIC_LENS = re.compile(r"^(up|down)_lantern$")
_RE_LANTERN_WRAP = re.compile(r"^floor_(\w+?)_lantern$")

# 방향별 점등색 fallback — lens prim 에 lantern:onColor 가 없을 때만 사용
# (실제 엘리베이터 관례 및 elevator.yaml 기본값과 정합: up=green, down=red)
_ON_EMISSIVE = {
    "up":   (0.0, 0.8, 0.0),
    "down": (0.8, 0.0, 0.0),
}
_OFF_EMISSIVE = (0.0, 0.0, 0.0)


class HallLanternController:

    def __init__(self, stage, cfg: ElevatorConfig):
        self.stage = stage
        self.cfg = cfg
        self._lanterns: dict[tuple[str, str], str] = {}  # (floor, "up"/"down") -> path
        # (floor, direction) -> 점등 전 emissiveColor 백업
        self._orig_emissive: dict[tuple[str, str], tuple] = {}

    # ─── Discovery ───

    def try_register(self, name: str, path: str) -> bool:
        match = _RE_HALL_LANTERN.match(name)      # 구 baked: floor_<N>_<dir>_lantern
        if match:
            self._lanterns[(match.group(1), match.group(2))] = path
            return True
        match = _RE_GENERIC_LENS.match(name)      # generic lens: <dir>_lantern
        if match:
            # 부모 wrapper floor_<N>_lantern(baked) 우선, 없으면 조상 floor scope(조립)
            wrapper_match = _RE_LANTERN_WRAP.match(parent_name(path))
            floor = wrapper_match.group(1) if wrapper_match else floor_from_ancestors(path)
            if floor is not None:
                self._lanterns[(floor, match.group(1))] = path
                return True
        return False

    def register(self, floor: str, direction: str, prim_path: str):
        self._lanterns[(floor, direction)] = prim_path

    def has(self, floor: str, direction: str) -> bool:
        return (floor, direction) in self._lanterns

    def observation_target_path(self, floor: str, direction: str):
        """Return the single physical lens prim for a hall/direction."""
        return self._lanterns.get((floor, direction))

    def log_discovery(self):
        print(f"    hall_lanterns: {sorted(self._lanterns.keys())}")

    # ─── Internal ───

    def _lens_shader(self, prim_path: str):
        """lens prim 에 바인딩된 material 의 surface shader 반환 (없으면 None)."""
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return None
        material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
        if not material or not material.GetPrim().IsValid():
            return None
        for child in material.GetPrim().GetChildren():
            if child.GetTypeName() == "Shader":
                return UsdShade.Shader(child)
        return None

    def _set_emissive(self, shader, color):
        emissive_input = shader.GetInput("emissiveColor")
        if not emissive_input:
            emissive_input = shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
        emissive_input.Set(Gf.Vec3f(*color))

    def _on_color(self, prim_path: str, direction: str):
        """lens prim 에 빌더가 baked 한 lantern:onColor 사용; 없으면 방향 기본색."""
        prim = self.stage.GetPrimAtPath(prim_path)
        if prim and prim.IsValid():
            attr = prim.GetAttribute("lantern:onColor")
            if attr and attr.IsValid() and attr.Get() is not None:
                return tuple(attr.Get())
        return _ON_EMISSIVE.get(direction, (1.0, 0.6, 0.0))

    # ─── On / Off ───

    def on(self, floor: str, direction: str):
        prim_path = self._lanterns.get((floor, direction))
        if not prim_path:
            print(f"  [Elevator] lantern not found: floor_{floor}_{direction}_lantern")
            return
        shader = self._lens_shader(prim_path)
        if shader is None:
            return
        if (floor, direction) not in self._orig_emissive:
            emissive_input = shader.GetInput("emissiveColor")
            current = emissive_input.Get() if emissive_input else None
            self._orig_emissive[(floor, direction)] = (
                tuple(current) if current is not None else _OFF_EMISSIVE)
        self._set_emissive(shader, self._on_color(prim_path, direction))

    def off(self, floor: str, direction: str):
        prim_path = self._lanterns.get((floor, direction))
        if not prim_path:
            return
        shader = self._lens_shader(prim_path)
        if shader is None:
            return
        orig = self._orig_emissive.get((floor, direction), _OFF_EMISSIVE)
        self._set_emissive(shader, orig)

    def all_off(self):
        """Restore every lens previously lit by this controller on episode reset."""
        for floor, direction in self._orig_emissive:
            self.off(floor, direction)
