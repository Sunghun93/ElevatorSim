"""scene_assembler — 런타임 씬 조립 (다층: facade 공유 + environment 풀 랜덤).

슬롯마다 두 부분을 참조한다:
    {env_prefix}/floor_<label>            (Xform scope, translate Z=floors.height(label))
        ├─ facade   ← 공유 facade USD (개구부 벽·call_panel·버튼·indicator·lantern)
        └─ env      ← 라이브러리에서 랜덤 선택한 (B)환경 USD (로비/방), +y 도킹
    {env_prefix}/cabin                    ← cabin USD (1회 배치; Z 는 CabinController 가 구동)

facade/env 가 floor_<label> scope 아래라, 컨트롤러가 scope 에서 label(=표시 층)을 파생한다.
pxr 외 의존 없음 — 경로/계획 계산은 컨테이너 밖 단위테스트 가능
(pxr 가 필요한 함수만 함수 본문에서 lazy import).

PLAN_multifloor_impl.md §3.1 참조.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Optional


@dataclass
class EpisodePlan:
    """한 에피소드의 운행 계획 (start→target, 진행 순 중간 정차 stops)."""
    start: str
    target: str
    stops: list = field(default_factory=list)

    def halts(self) -> list:
        """[start] + stops + [target] 를 진행 순서로, 중복 제거해 반환.
           모든 halt 가 distinct (B)환경을 받는다(중간 정차도 full 환경 — stub 폐기)."""
        ordered = [self.start, *self.stops, self.target]
        seen = set()
        unique = []
        for label in ordered:
            if label not in seen:
                seen.add(label)
                unique.append(label)
        return unique


def _resolve_asset(mapping: dict, label, random_gen) -> Optional[str]:
    """per-floor 자산 해석: mapping[label] 우선, 없으면 mapping['common'].
       값이 list/tuple 이면 random_gen.choice(랜덤), str 이면 그대로, 해석 불가면 None."""
    if not mapping:
        return None
    value = mapping.get(str(label))
    if value is None:
        value = mapping.get("common")
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return random_gen.choice(list(value)) if value else None
    return str(value)


@dataclass
class SceneLibrary:
    """재사용 USD 라이브러리 — per-floor exterior/env 해석 (config 기반).

    cabin_usd    : 공유 cabin(+door) 절대경로.
    exteriors    : {label|'common': value}. value = USD 절대경로(str) | [경로,...](슬롯마다 랜덤).
                   해석: floor L → exteriors[L] 우선, 없으면 exteriors['common'].
    environments : 동일 형식. 비거나 해석이 None 이면 그 슬롯은 env 생략(facade-only).

    구 방식(전 층 공유 facade + 랜덤 env 풀)은 `SceneLibrary.single(facade, cabin, env_pool)`.
    """
    cabin_usd: str
    exteriors: dict = field(default_factory=dict)
    environments: dict = field(default_factory=dict)

    @classmethod
    def single(cls, facade_usd: str, cabin_usd: str, env_pool=None) -> "SceneLibrary":
        """back-compat: 전 층 공유 facade(common) + 랜덤 env 풀(common=목록)."""
        return cls(
            cabin_usd=str(cabin_usd),
            exteriors={"common": str(facade_usd)},
            environments={"common": list(env_pool)} if env_pool else {},
        )

    def exterior_for(self, label, random_gen) -> Optional[str]:
        return _resolve_asset(self.exteriors, label, random_gen)

    def environment_for(self, label, random_gen) -> Optional[str]:
        return _resolve_asset(self.environments, label, random_gen)


def floor_scope_path(env_prefix: str, floor: str) -> str:
    """컨트롤러가 floor(label) 를 파생하는 scope 경로 (whole-segment `floor_<label>`)."""
    return f"{env_prefix}/floor_{floor}"


def _add_ref(stage, prim_path: str, ref_usd_abs: str, translate=(0.0, 0.0, 0.0)):
    """Xform prim 정의 + 절대경로 USD 참조 + translate. 정의한 prim 반환."""
    from pxr import UsdGeom, Gf
    prim = stage.DefinePrim(prim_path, 'Xform')
    prim.GetReferences().AddReference(str(ref_usd_abs))
    existing = prim.GetAttribute('xformOp:translate')
    if existing:
        existing.Set(Gf.Vec3d(*translate))
    else:
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*translate))
    # Reserved source-light subtree is inactive in the leaf so opening its original
    # integrated scene does not duplicate lights. Collector references enable it.
    lighting = stage.GetPrimAtPath(prim_path + '/_SourceScene')
    if lighting:
        lighting.SetActive(True)
    return prim


def _all_asset_paths(mapping: dict) -> list[str]:
    paths: list[str] = []
    for value in (mapping or {}).values():
        values = value if isinstance(value, (list, tuple)) else [value]
        for path in values:
            if path is not None and str(path) not in paths:
                paths.append(str(path))
    return paths


def _geometry_differences(reference, candidate, *, tolerance: float = 1.0e-9) -> list[str]:
    fields = (
        'doorway_width',
        'doorway_height',
        'wall_thickness',
        'selected_door_thickness',
        'cabin_root_y',
    )
    differences = []
    for field_name in fields:
        expected = float(getattr(reference, field_name))
        actual = float(getattr(candidate, field_name))
        if not math.isclose(expected, actual, rel_tol=0.0, abs_tol=tolerance):
            differences.append(
                f"{field_name}: cabin={expected:.9g}, facade={actual:.9g}")
    if reference.landing_door_present != candidate.landing_door_present:
        differences.append(
            f"landing_door_present: cabin={reference.landing_door_present}, "
            f"facade={candidate.landing_door_present}")
    return differences


def preflight_scene_geometry(library: SceneLibrary, cabin_spec) -> dict[str, object]:
    """Validate every possible facade before the first simulation step."""
    from asset_registry import get_asset_spec_from_dir

    for path in _all_asset_paths(library.environments):
        if not Path(path).is_file():
            raise FileNotFoundError(f'configured environment USD does not exist: {path}')

    if cabin_spec.geometry is None:
        raise ValueError(
            f"cabin asset spec has no resolved geometry: {cabin_spec.spec_path or '<fallback>'}")
    checked: dict[str, object] = {}
    for exterior_path in _all_asset_paths(library.exteriors):
        exterior_file = Path(exterior_path).resolve()
        if not exterior_file.is_file():
            raise FileNotFoundError(f"configured exterior USD does not exist: {exterior_file}")
        # hall_exterior.usda is emitted at the library root beside exactly one
        # *_spec.yaml. Do not walk arbitrary ancestors or select the first glob.
        exterior_spec = get_asset_spec_from_dir(exterior_file.parent)
        if exterior_spec.geometry is None:
            raise ValueError(
                f"exterior asset spec has no resolved geometry: "
                f"{exterior_spec.spec_path or exterior_file.parent}")
        differences = _geometry_differences(
            cabin_spec.geometry, exterior_spec.geometry)
        if differences:
            raise ValueError(
                f"facade/cabin geometry mismatch for exterior={exterior_file}, "
                f"cabin_spec={cabin_spec.spec_path}: " + '; '.join(differences))
        checked[str(exterior_file)] = exterior_spec
    return checked


def align_cabin_button_anchors(stage, cabin_path: str):
    """Match press-joint rest frames to composed button placement before physics.

    Manually moved buttons can retain old cabin-frame anchors. Author only the
    runtime layer; keep the moving-body frame, press limits and drive unchanged.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(stage.GetPrimAtPath(cabin_path)):
        if prim.GetName() != 'press_joint' or not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        joint = UsdPhysics.PrismaticJoint(prim)
        bodies = [rel.GetTargets() for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())]
        if any(len(paths) != 1 for paths in bodies):
            raise ValueError(f'button joint requires two bodies: {prim.GetPath()}')
        body0, body1 = [stage.GetPrimAtPath(paths[0]) for paths in bodies]
        if not body0 or not body1:
            raise ValueError(f'button joint has missing body: {prim.GetPath()}')
        frame1 = Gf.Matrix4d(1)
        frame1.SetRotate(Gf.Quatd(joint.GetLocalRot1Attr().Get() or Gf.Quatf(1)))
        frame1.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos1Attr().Get() or Gf.Vec3f(0)))
        frame0 = (frame1 * cache.GetLocalToWorldTransform(body1)
                  * cache.GetLocalToWorldTransform(body0).GetInverse())
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(frame0.ExtractTranslation()))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(frame0.ExtractRotationQuat()))


def assemble_cabin(stage, env_prefix: str, library: SceneLibrary, start_z: float,
                   *, asset_spec) -> str:
    """cabin 1회 배치. Manifest의 resolved Y로 벽 뒤 정렬, 초기 Z=start_z.
       landing(hall) 문이 벽 바로 뒤(shaft -Y) 개구부를 차지하므로, cabin(과 car 문)을
       층 문 두께·오프셋·운행 간격을 포함한 manifest 배치를 사용한다.
       이후 CabinController는 초기 배치와 연속 drive로 Z만 제어한다.
       반환: cabin prim 경로."""
    if asset_spec.geometry is None:
        raise ValueError(
            f"assemble_cabin requires resolved geometry in "
            f"{asset_spec.spec_path or '<asset spec>'}")
    cabin_path = f"{env_prefix}/cabin"
    _add_ref(stage, cabin_path, library.cabin_usd,
             translate=(0.0, asset_spec.geometry.cabin_root_y, float(start_z)))
    align_cabin_button_anchors(stage, cabin_path)
    expose_cabin_indicator(stage, cabin_path)
    return cabin_path


def expose_cabin_indicator(stage, cabin_path):
    """Keep authored display planes just in front of their solid frame."""
    from pxr import Usd, UsdGeom, Gf
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for prim in Usd.PrimRange(stage.GetPrimAtPath(cabin_path)):
        if prim.GetName() not in ('screen_number', 'screen_direction', 'screen_combined'):
            continue
        parent = prim.GetParent()
        frame = parent.GetChild('frame')
        if not frame or not prim.IsA(UsdGeom.Mesh):
            continue
        front = bounds.ComputeRelativeBound(frame, parent).ComputeAlignedRange().GetMax()[1]
        screen_front = bounds.ComputeRelativeBound(prim, parent).ComputeAlignedRange().GetMin()[1]
        if screen_front <= front:
            attr = prim.GetAttribute('xformOp:translate')
            if not attr or attr.Get() is None:
                raise ValueError(f'embedded indicator has no translation: {prim.GetPath()}')
            pos = Gf.Vec3d(attr.Get())
            pos[1] += front + .0005 - screen_front
            attr.Set(pos)
        # Imported screen winding may face into the frame despite outward normals.
        UsdGeom.Mesh(prim).CreateDoubleSidedAttr(True)


def assemble_landing_sills(stage, env_prefix, floors, *, asset_spec):
    """Join moving car-floor extensions to fixed landing sills with 5 mm clearance."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    # Leave clearance for the whole car, including the ceiling and closed doors,
    # to pass closed landing doors. A touching boundary is not a usable shaft.
    ceiling = stage.GetPrimAtPath(f'{env_prefix}/cabin/cabin_frame/ceiling')
    landing_rears = []
    for label in floors.floor_order:
        for side in ('left', 'right'):
            door = stage.GetPrimAtPath(f'{floor_scope_path(env_prefix, label)}/facade/landing_door/landing_{side}_door')
            if door:
                landing_rears.append(bounds.ComputeWorldBound(door).ComputeAlignedRange().GetMin()[1])
    moving_fronts = []
    for prim in [ceiling] + [stage.GetPrimAtPath(f'{env_prefix}/cabin/door/cabin_{side}_door') for side in ('left','right')]:
        if prim:
            moving_fronts.append(bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMax()[1])
    if moving_fronts and landing_rears:
        excess = max(moving_fronts) - (min(landing_rears) - asset_spec.geometry.shaft_clearance)
        if excess > 1e-6:
            if excess > .05:
                raise ValueError(f'car/landing door docking overlap too large: {excess:.3f} m')
            translate = stage.GetPrimAtPath(f'{env_prefix}/cabin').GetAttribute('xformOp:translate')
            position = Gf.Vec3d(translate.Get())
            position[1] -= excess
            translate.Set(position)
            print(f'  [Cabin] shaft clearance: moved car back {excess*1000:.2f} mm')
            bounds.Clear()
    cabin_floor = stage.GetPrimAtPath(f'{env_prefix}/cabin/cabin_frame/floor')
    if not cabin_floor:
        return []
    floor_bounds = bounds.ComputeWorldBound(cabin_floor).ComputeAlignedRange()
    floor_edge = floor_bounds.GetMax()[1]
    car_edge = floor_edge
    # A fixed bridge must not lie below the travelling car doors. Extend the
    # moving car floor to their front edge, then start the fixed sill beyond it.
    for side in ('left', 'right'):
        door = stage.GetPrimAtPath(f'{env_prefix}/cabin/door/cabin_{side}_door')
        if door:
            car_edge = max(car_edge, bounds.ComputeWorldBound(door).ComputeAlignedRange().GetMax()[1])
    if car_edge > floor_edge + .001:
        parent = stage.GetPrimAtPath(f'{env_prefix}/cabin/cabin_frame')
        local = UsdGeom.XformCache().GetLocalToWorldTransform(parent).GetInverse()
        center = local.Transform(Gf.Vec3d(0, (floor_edge + car_edge)/2 - .005, floor_bounds.GetMax()[2] - .02))
        cube = UsdGeom.Cube.Define(stage, f'{env_prefix}/cabin/cabin_frame/boarding_sill')
        cube.GetSizeAttr().Set(1)
        UsdGeom.Xformable(cube).ClearXformOpOrder()
        UsdGeom.Xformable(cube).AddTranslateOp().Set(center)
        UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(asset_spec.geometry.doorway_width, car_edge-floor_edge+.01, .04))
        cube.CreateDisplayColorAttr([Gf.Vec3f(.35)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    created = []
    for label in floors.floor_order:
        facade = f'{floor_scope_path(env_prefix, label)}/facade'
        floor = stage.GetPrimAtPath(f'{facade}/wall/floor')
        if not floor:
            continue
        extent = bounds.ComputeWorldBound(floor).ComputeAlignedRange()
        begin, end = car_edge + .005, extent.GetMin()[1] + .01
        if extent.GetMin()[1] - car_edge <= .005:
            continue
        path = f'{floor_scope_path(env_prefix, label)}/landing_sill'
        cube = UsdGeom.Cube.Define(stage, path)
        cube.GetSizeAttr().Set(1)
        xf = UsdGeom.Xformable(cube)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(0, (begin+end)/2, extent.GetMax()[2]-floors.height(label)-.02))
        xf.AddScaleOp().Set(Gf.Vec3f(asset_spec.geometry.doorway_width, end-begin, .04))
        cube.CreateDisplayColorAttr([Gf.Vec3f(.35)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        created.append(path)
    return created


def assemble_floors(stage, env_prefix: str, floors, plan: EpisodePlan,
                    library: SceneLibrary, *, random_gen, env_dock_y: float = 0.0) -> dict:
    """per-episode 층 조립. plan 의 모든 halt 슬롯마다 exterior(facade) + env 참조(config 해석).

    floors     : FloorModel — height(label) = 압축 슬롯 Z 제공.
    random_gen        : random.Random — exterior/env 가 목록일 때의 선택 재현용.
    env_dock_y : (B)환경을 facade 너머(+y)로 미는 도킹 오프셋(local Y).
    반환: {label: {'facade': path|None, 'exterior': usd|None, 'env': usd|None}} (재현/로깅).
    """
    from pxr import UsdGeom, Gf
    authored: dict = {}
    for label in plan.halts():
        slot_z = floors.height(label)
        scope_path = floor_scope_path(env_prefix, label)
        scope_prim = stage.DefinePrim(scope_path, 'Xform')
        UsdGeom.Xformable(scope_prim).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(slot_z)))

        exterior_usd = library.exterior_for(label, random_gen)
        facade_path = None
        if exterior_usd:
            _add_ref(stage, f"{scope_path}/facade", exterior_usd)
            facade_path = f"{scope_path}/facade"

        env_usd = library.environment_for(label, random_gen)
        if env_usd:
            _add_ref(stage, f"{scope_path}/env", env_usd,
                     translate=(0.0, float(env_dock_y), 0.0))

        authored[label] = {'facade': facade_path, 'exterior': exterior_usd, 'env': env_usd}
    return authored


def clear_floor_scopes(stage, env_prefix: str) -> list:
    """이전 에피소드의 {env_prefix}/floor_* prim 제거(reset 전). cabin/light/world 보존.
       반환: 제거한 scope 경로 목록."""
    removed = []
    env_root = stage.GetPrimAtPath(env_prefix)
    if not env_root.IsValid():
        return removed
    for child in list(env_root.GetChildren()):
        if child.GetName().startswith("floor_"):
            path = str(child.GetPath())
            stage.RemovePrim(path)
            removed.append(path)
    return removed
