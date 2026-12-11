"""IndicatorController — physical display discovery and timed state rendering.

One physical indicator frame contains either:

* ``screen_combined``: one display plane that alternates floor and direction.
* ``screen_number`` and/or ``screen_direction``: split/partial planes.

Screens are grouped by their direct physical wrapper, never merely by floor.
This prevents screens from different frames at the same hall location from
being merged or overwritten.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from elevator_config import ElevatorConfig
from indicator_texture import (
    IndicatorTextureCache,
    validate_indicator_config,
    validate_symbol_coverage,
)
from prim_naming import floor_from_ancestors


_RE_SCREEN = re.compile(r"^screen_(combined|number|direction)$")
_RE_HALL_WRAP = re.compile(r"^floor_(\w+?)_indicator")
_RE_CABIN_WRAP = re.compile(r"^cabin_indicator")
_RE_GENERIC_WRAP = re.compile(r"^indicator(_\d+)?$")


@dataclass
class _IndicatorSet:
    """Screen planes belonging to one physical indicator wrapper."""

    location: str
    wrapper_path: str
    combined_path: Optional[str] = None
    number_path: Optional[str] = None
    direction_path: Optional[str] = None
    combined_tex: Optional[Any] = None
    number_tex: Optional[Any] = None
    direction_tex: Optional[Any] = None

    @property
    def is_combined(self) -> bool:
        return self.combined_path is not None

    @property
    def mode(self) -> str:
        if self.is_combined:
            return "combined"
        if self.number_path and self.direction_path:
            return "split"
        return "partial"


class IndicatorController:

    def __init__(
        self,
        stage,
        cfg: ElevatorConfig,
        *,
        floor_order,
        random_gen: Optional[random.Random] = None,
    ):
        self.stage = stage
        self.cfg = cfg
        self._floor_order = tuple(str(floor) for floor in floor_order)
        _, styles, variants = validate_indicator_config(
            self._floor_order, cfg.floor_styles, cfg.arrow_variants
        )
        self._floor_styles = tuple(styles)
        self._arrow_variants = tuple(variants)
        self._random = random_gen or random.Random()
        self._active_style = self._floor_styles[0]
        self._active_arrow = self._arrow_variants[0]
        self._current_floor: Optional[str] = None
        self._current_direction: Optional[str] = None
        self._combined_interval = float(cfg.combined_screen_interval_sec)
        if not math.isfinite(self._combined_interval) or self._combined_interval <= 0.0:
            raise ValueError(
                "combined_screen_interval_sec must be finite and positive: "
                f"{cfg.combined_screen_interval_sec!r}"
            )
        self._combined_elapsed = 0.0
        self._combined_show_floor = True

        # location -> wrapper path -> physical display
        self._indicators: dict[str, dict[str, _IndicatorSet]] = {}
        # discovery accumulator: (location, wrapper path) -> {kind: screen path}
        self._accum: dict[tuple[str, str], dict[str, str]] = {}
        self._texture_cache = IndicatorTextureCache()

    @property
    def display_state(self) -> tuple[Optional[str], Optional[str]]:
        return self._current_floor, self._current_direction

    def resample_style(self):
        """Resample once at an episode/trip boundary using the injected RNG."""
        if getattr(self.cfg, 'appearance_policy', None) is not None:
            return
        if getattr(self.cfg, 'preserve_source_appearance', False):
            return
        self._active_style = self._random.choice(self._floor_styles)
        self._active_arrow = self._random.choice(self._arrow_variants)
        # A repeated floor/direction still needs a new texture after style changes.
        self._current_floor = None
        self._current_direction = None
        print(
            f"  [Elevator] indicator style: {self._active_style}, "
            f"arrow variant: {self._active_arrow}"
        )

    def apply_style(self, style, arrow_variant):
        """Apply an explicit collector selection without consuming another RNG."""
        if style not in self._floor_styles or arrow_variant not in self._arrow_variants:
            raise ValueError(f'unknown indicator selection: {style}/{arrow_variant}')
        floor, direction = self.display_state
        self._active_style, self._active_arrow = style, arrow_variant
        self._current_floor = self._current_direction = None
        if floor is not None:
            self.set_display_state(floor, direction)

    # ─── Discovery ───

    def try_register(self, name: str, path: str) -> bool:
        """Register one screen and derive location from its physical wrapper."""
        match = _RE_SCREEN.fullmatch(name)
        if not match:
            return False
        kind = match.group(1)
        wrapper_path = path.rsplit("/", 1)[0]
        wrapper_name = wrapper_path.rsplit("/", 1)[-1]
        hall_match = _RE_HALL_WRAP.match(wrapper_name)
        if hall_match:
            location = f"hall:{hall_match.group(1)}"
        elif _RE_CABIN_WRAP.match(wrapper_name):
            location = "cabin"
        elif _RE_GENERIC_WRAP.fullmatch(wrapper_name):
            floor = floor_from_ancestors(path)
            if floor is None:
                return False
            location = f"hall:{floor}"
        else:
            return False

        key = (location, wrapper_path)
        kinds = self._accum.setdefault(key, {})
        previous = kinds.get(kind)
        if previous is not None and previous != path:
            raise ValueError(
                f"duplicate indicator screen kind {kind!r} in physical wrapper "
                f"{wrapper_path}: {previous}, {path}"
            )
        kinds[kind] = path
        return True

    def finalize_discovery(self):
        """Build physical indicator sets after the stage traversal completes."""
        for (location, wrapper_path), kinds in sorted(self._accum.items()):
            indicator_set = _IndicatorSet(
                location=location,
                wrapper_path=wrapper_path,
                combined_path=kinds.get("combined"),
                number_path=kinds.get("number"),
                direction_path=kinds.get("direction"),
            )
            self._indicators.setdefault(location, {})[wrapper_path] = indicator_set
        self._accum.clear()

    def validate_symbols(self):
        """Validate only symbol families required by discovered screen kinds."""
        indicator_sets = list(self._sets())
        if not indicator_sets:
            return
        require_floor = any(
            item.combined_path or item.number_path for item in indicator_sets
        )
        require_arrow = any(
            item.combined_path or item.direction_path for item in indicator_sets
        )
        validate_symbol_coverage(
            self.cfg.symbol_dir,
            floors=self._floor_order,
            floor_styles=self._floor_styles,
            arrow_variants=self._arrow_variants,
            require_floor=require_floor,
            require_arrow=require_arrow,
        )

    def register(
        self,
        location: str,
        combined: Optional[str] = None,
        number: Optional[str] = None,
        direction: Optional[str] = None,
    ):
        """Manual registration for assets outside the naming convention."""
        paths = [path for path in (combined, number, direction) if path]
        if not paths:
            raise ValueError(f"manual indicator registration has no screen: {location}")
        wrappers = {path.rsplit("/", 1)[0] for path in paths}
        if len(wrappers) != 1:
            raise ValueError(
                f"manual indicator screens must share one physical wrapper: {paths}"
            )
        wrapper_path = wrappers.pop()
        self._indicators.setdefault(location, {})[wrapper_path] = _IndicatorSet(
            location=location,
            wrapper_path=wrapper_path,
            combined_path=combined,
            number_path=number,
            direction_path=direction,
        )

    def _sets(self):
        for location in sorted(self._indicators):
            for wrapper_path in sorted(self._indicators[location]):
                yield self._indicators[location][wrapper_path]

    def has(self, location: str) -> bool:
        return bool(self._indicators.get(location))

    def log_discovery(self):
        for indicator_set in self._sets():
            print(
                f"    indicator    : {indicator_set.location:10s} "
                f"[{indicator_set.mode}] wrapper={indicator_set.wrapper_path}"
            )

    def list_indicators(self) -> dict[str, str]:
        output = {}
        for location, by_wrapper in sorted(self._indicators.items()):
            modes = [by_wrapper[path].mode for path in sorted(by_wrapper)]
            output[location] = modes[0] if len(modes) == 1 else f"multiple[{','.join(modes)}]"
        return output

    def observation_target_path(self, location: str) -> Optional[str]:
        """Return one deterministic physical screen, never a synthetic ROI."""
        indicator_sets = [
            self._indicators[location][path]
            for path in sorted(self._indicators.get(location, {}))
        ]
        for attribute in ("combined_path", "number_path", "direction_path"):
            for indicator_set in indicator_sets:
                path = getattr(indicator_set, attribute)
                if path:
                    return path
        return None

    # ─── Material build ───

    def build_materials(self):
        """Bind one independent emissive material to every physical screen."""
        from material_factory import bind_material, make_emissive_material

        for index, indicator_set in enumerate(self._sets()):
            safe_location = indicator_set.location.replace(":", "_")
            for kind, path_attribute in (
                ("combined", "combined_path"),
                ("number", "number_path"),
                ("direction", "direction_path"),
            ):
                prim_path = getattr(indicator_set, path_attribute)
                if not prim_path:
                    continue
                if getattr(self.cfg, 'preserve_source_appearance', False):
                    from source_appearance import clone_bound_material
                    from pxr import Usd, UsdShade
                    preserved = clone_bound_material(
                        self.stage, prim_path,
                        f'{self.cfg.env_prefix}/Looks/_SourceInd_{safe_location}_{index}_{kind}')
                    if preserved:
                        candidates = []
                        for shader_prim in Usd.PrimRange(preserved.GetPrim()):
                            shader = UsdShade.Shader(shader_prim)
                            if not shader:
                                continue
                            for name in ('diffuse_texture', 'file'):
                                texture = shader.GetInput(name)
                                if texture:
                                    candidates.append(texture)
                        if len(candidates) == 1:
                            setattr(indicator_set, f'{kind}_tex', candidates[0])
                            continue
                        # Do not silently replace an authored opaque/glass finish with another shader.
                        raise ValueError(f'authored indicator needs an unambiguous display texture input: {prim_path}')
                material, texture = make_emissive_material(
                    self.stage,
                    f"{self.cfg.env_prefix}/Looks/_Ind_{safe_location}_{index}_{kind}",
                )
                bind_material(self.stage, prim_path, material)
                setattr(indicator_set, f"{kind}_tex", texture)

    # ─── Texture paths and atomic display state ───

    def _floor_tex(self, floor: str) -> Path:
        return (
            Path(self.cfg.symbol_dir)
            / "indicator"
            / "floor"
            / floor
            / f"floor_{floor}_{self._active_style}.png"
        )

    def _arrow_tex(self, frame: str, direction: str) -> Path:
        return (
            Path(self.cfg.symbol_dir)
            / "indicator"
            / "arrow"
            / direction
            / frame
            / f"{frame}_{direction}_{self._active_arrow}.png"
        )

    @staticmethod
    def _set_texture(texture_input, texture_path):
        if texture_input is not None:
            from pxr import Sdf

            texture_input.Set(Sdf.AssetPath(str(texture_path)))

    def set_display_state(self, floor: str, direction: Optional[str] = None):
        """Apply a new logical state and restart combined screens from floor."""
        floor = str(floor)
        if floor not in self._floor_order:
            raise ValueError(
                f"indicator floor {floor!r} is not in floor_order {list(self._floor_order)}"
            )
        if direction not in (None, "up", "down"):
            raise ValueError(f"indicator direction must be up|down|None: {direction!r}")
        if (floor, direction) == (self._current_floor, self._current_direction):
            return

        floor_texture = self._floor_tex(floor)
        arrow_texture = self._arrow_tex("whole", direction) if direction else None
        black_texture = self._texture_cache.black_texture()
        self._combined_elapsed = 0.0
        self._combined_show_floor = True

        for indicator_set in self._sets():
            self._set_texture(indicator_set.number_tex, floor_texture)
            self._set_texture(
                indicator_set.direction_tex,
                arrow_texture if arrow_texture is not None else black_texture,
            )
            if indicator_set.combined_tex is not None:
                self._set_texture(indicator_set.combined_tex, floor_texture)

        self._current_floor = floor
        self._current_direction = direction
        direction_text = direction or "idle"
        print(
            f"  [Elevator] DISPLAY floor={floor} direction={direction_text} "
            f"style={self._active_style} arrow_variant={self._active_arrow}"
        )

    def update(self, dt: float):
        """Advance the floor/direction alternation on physical combined screens."""
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"indicator dt must be finite and non-negative: {dt!r}")
        if self._current_floor is None or self._current_direction is None:
            return

        self._combined_elapsed += dt
        transitions = int(self._combined_elapsed / self._combined_interval)
        if transitions <= 0:
            return
        self._combined_elapsed -= transitions * self._combined_interval
        if transitions % 2 == 0:
            return

        self._combined_show_floor = not self._combined_show_floor
        texture = (
            self._floor_tex(self._current_floor)
            if self._combined_show_floor
            else self._arrow_tex("whole", self._current_direction)
        )
        for indicator_set in self._sets():
            self._set_texture(indicator_set.combined_tex, texture)

    def apply_idle_state(self):
        """Apply the configured bootstrap parked floor with no stale arrow."""
        if self.cfg.current_floor:
            self.set_display_state(str(self.cfg.current_floor), direction=None)
