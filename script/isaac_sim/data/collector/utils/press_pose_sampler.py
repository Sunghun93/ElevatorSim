"""press_pose_sampler — 누름 pose 샘플러 (순수 기하, host 테스트 대상).

auto 수집의 에피소드마다 **최종 press-target EE pose** 1개를 뽑는다. PLAN_auto_collection §3.

설계 경계(중요):
- 이 모듈은 **순수 기하** — USD/pxr 비의존. 입력을 **숫자(plain)** 로 받는다.
- 버튼 앞 접촉면 추출(`button_geometry()` = body 中心 → `+body.depth/2` 앞면 보정) + bbox half-extent 계산은
  **호출측(mode_auto, USD stage 필요)의 몫**. 여기엔 이미 보정된 앞면 중심점이 들어온다.
- 깊이는 **샘플러가 단일 소유** → ee_target pose 에 굽는다(executor 는 깊이를 다시 안 더함, 이중화 금지).

좌표/규약:
- 모든 벡터/점은 **호출측이 준 동일 좌표계**(보통 world). 샘플러는 frame 무관.
- `inward_normal` = 버튼 안쪽 법선 = press 방향(누르는 방향).
- 면은 **shape-agnostic**: 법선 ⟂ 두 in-plane 축(`face_axis_first`/`face_axis_second`) + 각 half-extent 로 표현
  (원/타원/사각/직사각 무관 — 단일 "반경" 가정 안 함).
- 출력 quaternion = **(w, x, y, z)** (USD Gf.Quat 규약). EE 의 `approach_axis_in_ee`(기본 +Z)가
  샘플된 접근 방향으로 향하고, 버튼 수직축 정렬에 명시적 `roll_offset_deg`를 더한 완전 6-DOF 자세.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

Vector3 = Sequence[float]


# ─────────────────────────── 순수 벡터 헬퍼(numpy 비의존) ───────────────────────────

def _dot(vector_a: Vector3, vector_b: Vector3) -> float:
    return vector_a[0] * vector_b[0] + vector_a[1] * vector_b[1] + vector_a[2] * vector_b[2]


def _finite_vector3(name: str, vector: Vector3) -> tuple:
    try:
        result = tuple(float(component) for component in vector)
    except (TypeError, ValueError) as conversion_error:
        raise ValueError(f"{name}은 숫자 3개여야 합니다: {vector!r}") from conversion_error
    if len(result) != 3 or not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name}은 유한한 숫자 3개여야 합니다: {result}")
    return result


def _cross(vector_a: Vector3, vector_b: Vector3) -> tuple:
    return (
        vector_a[1] * vector_b[2] - vector_a[2] * vector_b[1],
        vector_a[2] * vector_b[0] - vector_a[0] * vector_b[2],
        vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0],
    )


def _add(vector_a: Vector3, vector_b: Vector3) -> tuple:
    return (vector_a[0] + vector_b[0], vector_a[1] + vector_b[1], vector_a[2] + vector_b[2])


def _scale(vector: Vector3, factor: float) -> tuple:
    return (vector[0] * factor, vector[1] * factor, vector[2] * factor)


def _rotate_about_axis(vector: Vector3, axis_unit: Vector3, angle_rad: float) -> tuple:
    """Rodrigues 공식으로 vector를 axis_unit 둘레 오른손 법칙 angle_rad만큼 회전."""
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    return _add(
        _add(
            _scale(vector, cosine),
            _scale(_cross(axis_unit, vector), sine),
        ),
        _scale(axis_unit, _dot(axis_unit, vector) * (1.0 - cosine)),
    )


def _length(vector: Vector3) -> float:
    return math.sqrt(_dot(vector, vector))


def _normalize(vector: Vector3) -> tuple:
    norm = _length(vector)
    if norm < 1e-12:
        raise ValueError(f"영벡터는 정규화 불가: {tuple(vector)}")
    return (vector[0] / norm, vector[1] / norm, vector[2] / norm)


def _perpendicular(unit_vector: Vector3) -> tuple:
    """unit_vector 에 수직인 임의 단위벡터(가장 안 정렬된 기저축과 cross)."""
    reference = (1.0, 0.0, 0.0) if abs(unit_vector[0]) < 0.9 else (0.0, 1.0, 0.0)
    return _normalize(_cross(unit_vector, reference))


def _quat_normalize(quaternion: Sequence[float]) -> tuple:
    norm = math.sqrt(sum(component * component for component in quaternion))
    if norm < 1e-12:
        raise ValueError("영 quaternion")
    return tuple(component / norm for component in quaternion)


def _orthonormalize(primary_unit: Vector3, reference: Vector3) -> tuple:
    """reference 에서 primary 성분을 제거한 단위벡터(primary 에 수직). reference ∥ primary 라
    수직 성분이 사라지면(roll 기준축이 접근축과 평행) 결정적 임의 수직축으로 폴백한다."""
    projection = _dot(reference, primary_unit)
    perpendicular = _add(reference, _scale(primary_unit, -projection))
    length = _length(perpendicular)
    if length < 1e-9:
        return _perpendicular(primary_unit)
    return _scale(perpendicular, 1.0 / length)


def _rotation_to_quat(col_first: Vector3, col_second: Vector3, col_third: Vector3) -> tuple:
    """정규직교 3축(회전행렬 R 의 세 **열**) → quaternion (w,x,y,z). Shepperd 안정형(최대 대각성분 분기).

    col_first/second/third = R 의 1/2/3 열 = world 좌표축. R·(EE 기저) = (world 기저) 가 되도록 호출측이 구성."""
    row0_col0, row1_col0, row2_col0 = col_first
    row0_col1, row1_col1, row2_col1 = col_second
    row0_col2, row1_col2, row2_col2 = col_third
    trace = row0_col0 + row1_col1 + row2_col2
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        real = 0.25 * scale
        imag_x = (row2_col1 - row1_col2) / scale
        imag_y = (row0_col2 - row2_col0) / scale
        imag_z = (row1_col0 - row0_col1) / scale
    elif row0_col0 > row1_col1 and row0_col0 > row2_col2:
        scale = math.sqrt(1.0 + row0_col0 - row1_col1 - row2_col2) * 2.0
        real = (row2_col1 - row1_col2) / scale
        imag_x = 0.25 * scale
        imag_y = (row0_col1 + row1_col0) / scale
        imag_z = (row0_col2 + row2_col0) / scale
    elif row1_col1 > row2_col2:
        scale = math.sqrt(1.0 + row1_col1 - row0_col0 - row2_col2) * 2.0
        real = (row0_col2 - row2_col0) / scale
        imag_x = (row0_col1 + row1_col0) / scale
        imag_y = 0.25 * scale
        imag_z = (row1_col2 + row2_col1) / scale
    else:
        scale = math.sqrt(1.0 + row2_col2 - row0_col0 - row1_col1) * 2.0
        real = (row1_col0 - row0_col1) / scale
        imag_x = (row0_col2 + row2_col0) / scale
        imag_y = (row1_col2 + row2_col1) / scale
        imag_z = 0.25 * scale
    return _quat_normalize((real, imag_x, imag_y, imag_z))


def _quat_from_axis_pair(ee_approach_unit: Vector3, ee_up_unit: Vector3,
                         world_approach_unit: Vector3, world_up_ref: Vector3) -> tuple:
    """EE 의 (접근축, up축)을 world 의 (접근방향, up기준)으로 보내는 **완전 6-DOF** 자세 quaternion(w,x,y,z).

    shortest-arc(1축만 정합 → roll 임의)와 달리, 누름축 둘레 회전(손목 roll)을 up 기준축으로 **고정**한다:
    EE up축이 world up 기준(버튼 수직축)을 향하도록 직교 정렬 → 에피소드마다 reachable·일관된 손목 자세.
    """
    ee_up_ortho = _orthonormalize(ee_approach_unit, ee_up_unit)
    ee_side = _cross(ee_approach_unit, ee_up_ortho)
    world_up_ortho = _orthonormalize(world_approach_unit, world_up_ref)
    world_side = _cross(world_approach_unit, world_up_ortho)
    # R = Σ_k world_axis_k ⊗ ee_axis_k → R·(ee 기저)=(world 기저). 열 j = Σ_k world_k·ee_k[j].
    ee_axes = (ee_approach_unit, ee_up_ortho, ee_side)
    world_axes = (world_approach_unit, world_up_ortho, world_side)
    columns = []
    for axis_component in range(3):
        column = _add(_add(
            _scale(world_axes[0], ee_axes[0][axis_component]),
            _scale(world_axes[1], ee_axes[1][axis_component])),
            _scale(world_axes[2], ee_axes[2][axis_component]))
        columns.append(column)
    return _rotation_to_quat(columns[0], columns[1], columns[2])


def _quat_rotate(quaternion_wxyz: Sequence[float], vector: Vector3) -> tuple:
    """quaternion(w,x,y,z) 로 vector 회전(검증/역산용). v' = v + 2w(q×v) + 2 q×(q×v)."""
    real = quaternion_wxyz[0]
    imaginary = (quaternion_wxyz[1], quaternion_wxyz[2], quaternion_wxyz[3])
    first_cross = _cross(imaginary, vector)
    second_cross = _cross(imaginary, first_cross)
    return _add(vector, _add(_scale(first_cross, 2.0 * real), _scale(second_cross, 2.0)))


# ─────────────────────────── 샘플러 ───────────────────────────

@dataclass
class PressTarget:
    """샘플러 출력. position/quaternion 은 입력과 동일 좌표계."""
    position: tuple            # (x,y,z) — 최종 press-target(접촉점 + 깊이만큼 법선 안쪽)
    quaternion_wxyz: tuple     # (w,x,y,z) — EE approach_axis 가 접근 방향 향하는 자세
    depth: float               # 굽힌 press 깊이(m) — aux 로깅용
    contact_point: tuple       # 깊이 적용 전 면 접촉점(aux/디버그용)
    approach_direction: tuple  # 샘플된 접근 방향(법선 콘 내, 단위) — aux/디버그용


def sample_press_target(
    contact_center: Vector3,
    inward_normal: Vector3,
    face_axis_first: Vector3,
    face_axis_second: Vector3,
    face_half_extent: Sequence[float],
    *,
    approach_cone_deg: float,
    face_margin: float,
    depth_ratio: Sequence[float],
    press_ceiling: float,
    press_threshold: float,
    seed: int,
    approach_axis_in_ee: Vector3 = (0.0, 0.0, 1.0),
    up_axis_in_ee: Vector3 = (0.0, 1.0, 0.0),
    roll_offset_deg: float = 0.0,
) -> PressTarget:
    """앞 접촉면 정보 + 샘플 파라미터 → 최종 press-target EE pose 1개(시드 결정적).

    Args:
        contact_center:   앞 접촉면 중심점(호출측이 body 中心에서 +half_depth 보정한 값).
        inward_normal:    버튼 안쪽 법선 = press 방향(정규화됨/될 것).
        face_axis_first/second: 법선 ⟂ 두 in-plane 축(면 크기 축). 정규화될 것.
        face_half_extent: (half_first, half_second) — 각 축 절반 크기(m).
        approach_cone_deg: 법선 ±이 각도 콘 안에서 접근 방향 샘플.
        face_margin:      면 half-extent 대비 사용 비율(0~1; 가장자리 여유).
        depth_ratio:      (min,max) — 검출임계~press_ceiling 보간 비율(0~1).
        press_ceiling:    깊이 상한(m) < 버튼 하드 스토퍼. (검증: > press_threshold)
        press_threshold:  검출 임계(m) = 깊이 하한.
        seed:             run.seed + episode_index (재현).
        approach_axis_in_ee: EE 프레임에서 접근 방향이 될 축(기본 +Z). motion.approach_axis 와 일치해야.
        up_axis_in_ee:    EE 프레임에서 'up' 으로 둘 축(기본 +Y). 누름축 둘레 roll 을 고정하는 기준 —
                          이 축이 버튼 수직축(face_axis_second)을 향하도록 정렬한다(approach축과 ⟂ 권장).
        roll_offset_deg:  샘플된 접근축 기준 오른손 법칙 추가 roll(deg). 0이면 버튼 수직축 정렬 그대로.

    Returns:
        PressTarget(position, quaternion_wxyz, depth, contact_point, approach_direction).
    """
    contact_center = _finite_vector3("contact_center", contact_center)
    inward_normal = _finite_vector3("inward_normal", inward_normal)
    face_axis_first = _finite_vector3("face_axis_first", face_axis_first)
    face_axis_second = _finite_vector3("face_axis_second", face_axis_second)
    approach_axis_in_ee = _finite_vector3("approach_axis_in_ee", approach_axis_in_ee)
    up_axis_in_ee = _finite_vector3("up_axis_in_ee", up_axis_in_ee)

    if not math.isfinite(approach_cone_deg) or not (0.0 <= approach_cone_deg < 90.0):
        raise ValueError(f"approach_cone_deg는 0 이상 90 미만이어야 합니다: {approach_cone_deg}")
    if not math.isfinite(face_margin) or not (0.0 < face_margin <= 1.0):
        raise ValueError(f"face_margin은 0 초과 1 이하여야 합니다: {face_margin}")
    if not math.isfinite(press_threshold) or press_threshold < 0.0:
        raise ValueError(f"press_threshold는 유한한 0 이상 값이어야 합니다: {press_threshold}")
    if not math.isfinite(press_ceiling):
        raise ValueError(f"press_ceiling은 유한해야 합니다: {press_ceiling}")
    if not math.isfinite(roll_offset_deg):
        raise ValueError(f"roll_offset_deg는 유한해야 합니다: {roll_offset_deg}")
    if press_ceiling <= press_threshold:
        raise ValueError(f"press_ceiling({press_ceiling}) > press_threshold({press_threshold}) 이어야")
    try:
        depth_ratio_values = tuple(float(value) for value in depth_ratio)
    except (TypeError, ValueError) as conversion_error:
        raise ValueError(f"depth_ratio는 숫자 2개여야 합니다: {depth_ratio!r}") from conversion_error
    if len(depth_ratio_values) != 2:
        raise ValueError(f"depth_ratio는 숫자 2개여야 합니다: {depth_ratio_values}")
    ratio_min, ratio_max = depth_ratio_values
    if not all(math.isfinite(value) for value in depth_ratio_values) or not (
        0.0 <= ratio_min <= ratio_max <= 1.0
    ):
        raise ValueError(f"depth_ratio 는 0<=min<=max<=1: {tuple(depth_ratio)}")

    normal_unit = _normalize(inward_normal)
    axis_first_unit = _normalize(face_axis_first)
    axis_second_unit = _normalize(face_axis_second)
    approach_axis_unit = _normalize(approach_axis_in_ee)
    up_axis_unit = _normalize(up_axis_in_ee)
    try:
        half_extents = tuple(float(value) for value in face_half_extent)
    except (TypeError, ValueError) as conversion_error:
        raise ValueError(
            f"face_half_extent는 양의 숫자 2개여야 합니다: {face_half_extent!r}"
        ) from conversion_error
    if (
        len(half_extents) != 2
        or not all(math.isfinite(value) and value > 0.0 for value in half_extents)
    ):
        raise ValueError(f"face_half_extent는 양의 유한값 2개여야 합니다: {half_extents}")
    half_first, half_second = half_extents

    orthogonality_tolerance = 1e-4
    axis_pairs = (
        ("inward_normal", normal_unit, "face_axis_first", axis_first_unit),
        ("inward_normal", normal_unit, "face_axis_second", axis_second_unit),
        ("face_axis_first", axis_first_unit, "face_axis_second", axis_second_unit),
    )
    for first_name, first_axis, second_name, second_axis in axis_pairs:
        if abs(_dot(first_axis, second_axis)) > orthogonality_tolerance:
            raise ValueError(f"{first_name}와 {second_name}은 서로 수직이어야 합니다")

    random_gen = random.Random(seed)

    # 1) 접촉점: 면 안에서 face_margin 내 2축 사각 랜덤(중심 X·가장자리 마진).
    offset_first = random_gen.uniform(-1.0, 1.0) * half_first * face_margin
    offset_second = random_gen.uniform(-1.0, 1.0) * half_second * face_margin
    contact_point = _add(
        contact_center,
        _add(_scale(axis_first_unit, offset_first), _scale(axis_second_unit, offset_second)),
    )

    # 2) 깊이: depth_ratio 보간(검출임계~ceiling) — 샘플러가 단일 소유, ceiling < 스토퍼 보장.
    depth_span = press_ceiling - press_threshold
    sampled_ratio = random_gen.uniform(ratio_min, ratio_max)
    depth = press_threshold + sampled_ratio * depth_span

    # 3) 최종 press-target 위치 = 접촉점에서 법선 안쪽으로 depth.
    position = _add(contact_point, _scale(normal_unit, depth))

    # 4) 접근 방향: 법선 콘 안 균일(구면 캡). polar∈[0,cone], azimuth∈[0,2π).
    cone_rad = math.radians(approach_cone_deg)
    polar = math.acos(1.0 - random_gen.random() * (1.0 - math.cos(cone_rad)))
    azimuth = random_gen.uniform(0.0, 2.0 * math.pi)
    tilt_in_plane = _add(
        _scale(axis_first_unit, math.cos(azimuth)),
        _scale(axis_second_unit, math.sin(azimuth)),
    )
    # normal ⟂ tilt_in_plane (둘 다 단위) → 합성도 단위. 콘 0°면 = 법선.
    approach_direction = _normalize(_add(
        _scale(normal_unit, math.cos(polar)),
        _scale(tilt_in_plane, math.sin(polar)),
    ))

    # 5) EE 자세: approach축은 approach_direction 에 정합. roll=0 기준은 버튼 수직축(axis_second)이며,
    #    그 기준을 접근축 둘레로 roll_offset_deg만큼 오른손 회전한다. 위치·깊이·접근 샘플은 불변이다.
    #    (1축만 맞추는 shortest-arc 는 roll 이 임의로 결정돼 IK 가 손목을 꺾은 도달불가/특이점 자세를
    #    내고 PTP 궤적이 휘둘렸다 — up 기준 + 명시적 offset으로 완전 6-DOF를 고정한다.)
    world_up_ref = _rotate_about_axis(
        axis_second_unit, approach_direction, math.radians(roll_offset_deg)
    )
    quaternion_wxyz = _quat_from_axis_pair(
        approach_axis_unit, up_axis_unit, approach_direction, world_up_ref)

    return PressTarget(
        position=tuple(position),
        quaternion_wxyz=tuple(quaternion_wxyz),
        depth=depth,
        contact_point=tuple(contact_point),
        approach_direction=tuple(approach_direction),
    )
