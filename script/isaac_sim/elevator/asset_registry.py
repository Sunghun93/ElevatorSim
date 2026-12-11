"""ElevatorAssetSpec registry — asset_id 별 USD 자산 고유 스펙.

floor_order 출처 우선순위:
  1. 실행하는 USD 와 같은 폴더의 `<usd_stem>_spec.yaml` 의 building.floors
     (빌드가 자산 옆에 복사해 둔 spec → 자산이 self-describing).
     ⚠️ glob 이 아니라 USD 파일명(stem)으로 정확히 1개를 지목하므로, 폴더에
        *_spec.yaml 이 여러 개 있어도 실행 USD 에 해당하는 것만 읽는다.
  2. 아래 ELEVATOR_ASSETS 하드코딩 (spec yaml 이 없거나 building.floors 누락 시 fallback).
"""

from dataclasses import dataclass
import math
from pathlib import Path
import sys


_GEOMETRY_RESOLVER_DIR = Path(__file__).resolve().parents[1] / "envs" / "elevator"
if str(_GEOMETRY_RESOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(_GEOMETRY_RESOLVER_DIR))
from geometry_resolver import resolve_elevator_geometry  # noqa: E402


@dataclass(frozen=True)
class ElevatorGeometrySpec:
    """Runtime docking subset of a generated elevator geometry manifest."""

    doorway_width: float
    doorway_height: float
    wall_width: float
    wall_height: float
    wall_thickness: float
    selected_door_thickness: float
    landing_door_present: bool
    car_door_present: bool
    cabin_root_y: float
    source: str = "resolved_geometry"
    shaft_clearance: float = 0.005

    def compatibility_key(self) -> tuple:
        """Dimensions that every facade sharing one moving cabin must match."""
        return (
            self.doorway_width,
            self.doorway_height,
            self.wall_thickness,
            self.selected_door_thickness,
            self.landing_door_present,
            self.cabin_root_y,
            self.shaft_clearance,
        )


@dataclass(frozen=True)
class ElevatorAssetSpec:
    """USD 자산 고유 스펙. 자산마다 다른 값.

    높이 모델은 균일(uniform) — height(f) = base_z + floor_spacing*(idx(f)-idx(ref)).
    floors/height 모델 모두 building 섹션(USD 옆 _spec.yaml)에서 로드된다.
    """

    # bottom-to-top order, used for sequence path resolution
    floor_order: list[str]
    # 균일 높이 모델 (building 섹션)
    base_z: float = 0.0          # ref_floor 의 Z(m)
    floor_spacing: float = 3.5   # 층간 높이(m, 균일)
    ref_floor: str = "1"         # base_z 기준 층
    geometry: ElevatorGeometrySpec | None = None
    spec_path: str | None = None


# asset_id -> spec  (fallback: USD 옆 spec yaml 이 없을 때만 사용)
ELEVATOR_ASSETS: dict[str, ElevatorAssetSpec] = {
    "floor_5": ElevatorAssetSpec(
        floor_order=["B2", "B1", "1", "2", "3", "4", "5", "6", "7"],
    ),
    # 현재 elevator.yaml(name: hall_lantern_ev)의 cabin 층 집합.
    # ⚠️ floor_order 는 물리적 bottom→top 순서여야 함 — building.floors 의
    #    순서를 그대로 옮긴 것이니, 실제 층 스택 순서와 다르면 조정할 것.
    "hall_lantern_ev": ElevatorAssetSpec(
        floor_order=["P", "B1", "1", "2", "3", "4"],
    ),
    # Register new USD assets here.
    # "USD_name": ElevatorAssetSpec(
    #     floor_order=[floor order ],
    # ),
}


def _finite(value, path: str, *, allow_zero: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} must be a finite number") from exc
    valid = result >= 0.0 if allow_zero else result > 0.0
    if not math.isfinite(result) or not valid:
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{path} must be finite and {relation}, got {result!r}")
    return result


def _finite_signed(value, path: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{path} must be finite, got {result!r}")
    return result


def _runtime_geometry(data: dict, spec_path: Path) -> ElevatorGeometrySpec | None:
    resolved = data.get("resolved_geometry")
    schema_version = data.get("schema_version")
    if resolved is None:
        if schema_version is not None and int(schema_version) >= 2:
            raise ValueError(
                f"{spec_path}: schema_version={schema_version} requires resolved_geometry")
        structural = any(key in data for key in ("geometry", "wall", "door", "cabin"))
        if not structural:
            return None
        try:
            resolved = resolve_elevator_geometry(data)
        except Exception as exc:
            raise ValueError(
                f"{spec_path}: legacy geometry cannot be normalized: {exc}") from exc
        print(
            f"  [asset_registry] legacy geometry normalized for {spec_path}; "
            f"rebuild/migrate this asset to schema v2",
            flush=True,
        )
    if not isinstance(resolved, dict):
        raise ValueError(f"{spec_path}: resolved_geometry must be a mapping")
    version = resolved.get("version")
    if int(version) != 1:
        raise ValueError(
            f"{spec_path}: unsupported resolved_geometry.version={version!r}; expected 1")
    doorway = resolved.get("doorway") or {}
    wall = resolved.get("wall") or {}
    assembly = resolved.get("assembly") or {}
    if not wall:
        raise ValueError(
            f"{spec_path}: collector runtime library requires resolved wall geometry")
    return ElevatorGeometrySpec(
        doorway_width=_finite(
            doorway.get("width"), f"{spec_path}:resolved_geometry.doorway.width"),
        doorway_height=_finite(
            doorway.get("height"), f"{spec_path}:resolved_geometry.doorway.height"),
        wall_width=_finite(wall.get("width"), f"{spec_path}:resolved_geometry.wall.width"),
        wall_height=_finite(wall.get("height"), f"{spec_path}:resolved_geometry.wall.height"),
        wall_thickness=_finite(
            assembly.get("wall_thickness"),
            f"{spec_path}:resolved_geometry.assembly.wall_thickness"),
        selected_door_thickness=_finite(
            assembly.get("selected_door_thickness", 0.0),
            f"{spec_path}:resolved_geometry.assembly.selected_door_thickness",
            allow_zero=True,
        ),
        landing_door_present=bool(assembly.get("landing_door_present", False)),
        car_door_present=bool(assembly.get("car_door_present", False)),
        cabin_root_y=_finite_signed(
            assembly.get("cabin_root_y"),
            f"{spec_path}:resolved_geometry.assembly.cabin_root_y"),
        shaft_clearance=_finite(assembly.get("shaft_clearance", 0.005),
                                f"{spec_path}:resolved_geometry.assembly.shaft_clearance"),
        source=str(resolved.get("source", "resolved_geometry")),
    )


def _spec_from_yaml(spec_path: Path, *, require_floor_spacing: bool = False) -> "ElevatorAssetSpec | None":
    """spec yaml 의 building 섹션 → ElevatorAssetSpec. 실패/누락 시 None."""
    if not spec_path.is_file():
        return None
    try:
        import yaml
        with open(spec_path) as file_handle:
            data = yaml.safe_load(file_handle) or {}
    except Exception as exc:  # yaml 없음 / 파싱 오류 등
        print(f"  [asset_registry] {spec_path} 읽기 실패: {exc}")
        return None
    building_info = data.get("building") or {}
    floors = building_info.get("floors")
    if not floors:
        return None
    spacing_value = building_info.get("floor_spacing", 3.5)
    if require_floor_spacing:
        key_path = f"{spec_path}: building.floor_spacing"
        if "floor_spacing" not in building_info:
            raise ValueError(f"{key_path} is required for multifloor placement")
        if isinstance(spacing_value, bool):
            raise ValueError(f"{key_path} must be a finite positive number, not bool")
        spacing_value = _finite(spacing_value, key_path)
    return ElevatorAssetSpec(
        floor_order=[str(floor) for floor in floors],
        base_z=float(building_info.get("base_z", 0.0)),
        floor_spacing=float(spacing_value),
        ref_floor=str(building_info.get("ref_floor", "1")),
        geometry=_runtime_geometry(data, spec_path),
        spec_path=str(spec_path.resolve()),
    )


def _spec_from_usd(usd_path) -> "ElevatorAssetSpec | None":
    """USD 와 같은 폴더의 `<usd_stem>_spec.yaml` 에서 building → spec.
    실행 USD 의 stem 으로 정확히 매칭하므로 폴더 내 다른 *_spec.yaml 은 무시된다."""
    if not usd_path:
        return None
    usd_file = Path(usd_path)
    return _spec_from_yaml(usd_file.with_name(f"{usd_file.stem}_spec.yaml"))


def get_asset_spec_from_dir(lib_dir) -> ElevatorAssetSpec:
    """라이브러리 디렉토리(런타임 조립용)의 `*_spec.yaml` building → spec.
    빌드가 복사한 `<name>_spec.yaml` 정확히 1개와 명시적인 유한 양수
    building.floor_spacing을 요구한다(collector 고정 간격 fallback 없음).

    여러 spec 중 정렬상 첫 파일을 고르면 facade/cabin과 무관한 floor model을
    조용히 사용할 수 있으므로 0개와 복수 파일을 모두 fail-fast한다.
    """
    dir_path = Path(lib_dir).resolve()
    matches = sorted(dir_path.glob("*_spec.yaml"))
    if not matches:
        raise FileNotFoundError(
            f"no '*_spec.yaml' in lib-dir {dir_path} — build_elevator.py 로 먼저 빌드 필요")
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one '*_spec.yaml' in lib-dir {dir_path}, "
            f"found {len(matches)}: {[path.name for path in matches]}"
        )
    spec_path = matches[0]
    spec = _spec_from_yaml(spec_path, require_floor_spacing=True)
    if spec is None:
        raise ValueError(f"{spec_path} 에 building.floors 가 없음")
    print(f"  [asset_registry] spec={spec_path} floor_order={spec.floor_order} "
          f"floor_spacing={spec.floor_spacing:g}m")
    return spec


def get_asset_spec(asset_id: str, usd_path=None) -> ElevatorAssetSpec:
    """USD 옆 spec yaml 우선, 없으면 asset_id 하드코딩 fallback."""
    spec = _spec_from_usd(usd_path)
    if spec is not None:
        print(f"  [asset_registry] floor_order from spec yaml: {spec.floor_order}")
        return spec

    if asset_id not in ELEVATOR_ASSETS:
        raise KeyError(
            f"Unknown asset_id={asset_id!r} and no usable `<usd>_spec.yaml` next to "
            f"the USD. Known asset_ids: {sorted(ELEVATOR_ASSETS.keys())}. "
            f"Pass a USD whose sibling spec yaml has `building.floors`, or register "
            f"the asset in asset_registry.py."
        )
    print(f"  [asset_registry] floor_order from hardcoded registry[{asset_id!r}]: "
          f"{ELEVATOR_ASSETS[asset_id].floor_order}")
    return ELEVATOR_ASSETS[asset_id]
