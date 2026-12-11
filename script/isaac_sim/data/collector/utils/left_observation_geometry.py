"""왼손목 관측 목표용 순수 SE(3) 기하.

Isaac/ROS에 의존하지 않는다. 고정 스폰에서 계측한 ``button→camera`` 기준 변환을
랜덤 스폰 뒤에도 재사용하고, camera 목표를 Cyclo가 제어하는 ``arm_l_link7`` 목표로
역산한다. quaternion 규약은 전 구간 ``(w, x, y, z)``다.
"""

import math
from typing import Sequence


_EPSILON = 1e-9


def _vector3(name: str, values: Sequence[float]) -> tuple:
    result = tuple(float(value) for value in values)
    if len(result) != 3 or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name}은 유한한 3-vector여야 합니다: {values}")
    return result


def _quaternion(name: str, values: Sequence[float]) -> tuple:
    result = tuple(float(value) for value in values)
    if len(result) != 4 or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name}은 유한한 quaternion(wxyz)이어야 합니다: {values}")
    norm = math.sqrt(sum(value * value for value in result))
    if norm < _EPSILON:
        raise ValueError(f"{name}은 영 quaternion일 수 없습니다")
    return tuple(value / norm for value in result)


def _add(first: tuple, second: tuple) -> tuple:
    return tuple(first[index] + second[index] for index in range(3))


def _subtract(first: tuple, second: tuple) -> tuple:
    return tuple(first[index] - second[index] for index in range(3))


def _scale(vector: tuple, scalar: float) -> tuple:
    return tuple(value * scalar for value in vector)


def _dot(first: tuple, second: tuple) -> float:
    return sum(first[index] * second[index] for index in range(3))


def _cross(first: tuple, second: tuple) -> tuple:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _normalize(name: str, vector: Sequence[float]) -> tuple:
    result = _vector3(name, vector)
    norm = math.sqrt(_dot(result, result))
    if norm < _EPSILON:
        raise ValueError(f"{name}은 영벡터일 수 없습니다")
    return _scale(result, 1.0 / norm)


def quaternion_multiply(first: Sequence[float], second: Sequence[float]) -> tuple:
    """두 회전을 합성한다. 반환 회전은 ``first`` 다음 ``second``가 아니라 ``first * second``다."""
    aw, ax, ay, az = _quaternion("first", first)
    bw, bx, by, bz = _quaternion("second", second)
    return _quaternion(
        "product",
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
    )


def quaternion_conjugate(quaternion_wxyz: Sequence[float]) -> tuple:
    """단위 quaternion의 역회전."""
    real, imag_x, imag_y, imag_z = _quaternion("quaternion", quaternion_wxyz)
    return real, -imag_x, -imag_y, -imag_z


def quaternion_rotate(quaternion_wxyz: Sequence[float], vector: Sequence[float]) -> tuple:
    """quaternion으로 3-vector를 회전한다."""
    real, imag_x, imag_y, imag_z = _quaternion("quaternion", quaternion_wxyz)
    source = _vector3("vector", vector)
    imaginary = (imag_x, imag_y, imag_z)
    first_cross = _cross(imaginary, source)
    second_cross = _cross(imaginary, first_cross)
    return _add(source, _add(
        _scale(first_cross, 2.0 * real),
        _scale(second_cross, 2.0),
    ))


def compose_pose(parent_pose: tuple, child_pose: tuple) -> tuple:
    """``T_world_parent × T_parent_child``를 합성한다."""
    parent_position = _vector3("parent position", parent_pose[0])
    parent_quaternion = _quaternion("parent quaternion", parent_pose[1])
    child_position = _vector3("child position", child_pose[0])
    child_quaternion = _quaternion("child quaternion", child_pose[1])
    return (
        _add(parent_position, quaternion_rotate(parent_quaternion, child_position)),
        quaternion_multiply(parent_quaternion, child_quaternion),
    )


def inverse_pose(pose: tuple) -> tuple:
    """SE(3) pose의 역변환."""
    position = _vector3("position", pose[0])
    inverse_quaternion = quaternion_conjugate(pose[1])
    return (
        quaternion_rotate(inverse_quaternion, _scale(position, -1.0)),
        inverse_quaternion,
    )


def relative_pose(parent_world_pose: tuple, child_world_pose: tuple) -> tuple:
    """두 world pose로부터 ``T_parent_child``를 구한다."""
    return compose_pose(inverse_pose(parent_world_pose), child_world_pose)


def _quaternion_from_basis(axis_x: tuple, axis_y: tuple, axis_z: tuple) -> tuple:
    """열벡터가 주어진 회전행렬을 quaternion(wxyz)으로 변환한다."""
    matrix = (
        (axis_x[0], axis_y[0], axis_z[0]),
        (axis_x[1], axis_y[1], axis_z[1]),
        (axis_x[2], axis_y[2], axis_z[2]),
    )
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = (
            0.25 * scale,
            (matrix[2][1] - matrix[1][2]) / scale,
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[1][0] - matrix[0][1]) / scale,
        )
    elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
        quaternion = (
            (matrix[2][1] - matrix[1][2]) / scale,
            0.25 * scale,
            (matrix[0][1] + matrix[1][0]) / scale,
            (matrix[0][2] + matrix[2][0]) / scale,
        )
    elif matrix[1][1] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
        quaternion = (
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[0][1] + matrix[1][0]) / scale,
            0.25 * scale,
            (matrix[1][2] + matrix[2][1]) / scale,
        )
    else:
        scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
        quaternion = (
            (matrix[1][0] - matrix[0][1]) / scale,
            (matrix[0][2] + matrix[2][0]) / scale,
            (matrix[1][2] + matrix[2][1]) / scale,
            0.25 * scale,
        )
    return _quaternion("basis quaternion", quaternion)


def button_frame_pose(
    front_center: Sequence[float],
    inward_normal: Sequence[float],
    axis_u: Sequence[float],
    axis_v: Sequence[float],
) -> tuple:
    """버튼 앞면 pose를 만든다.

    버튼 frame은 local X=면 수평축, local Y=바깥쪽 법선, local Z=면 수직축이다.
    ``PressGeometry.normal``은 안쪽 법선이므로 부호를 반전한다.
    """
    position = _vector3("front_center", front_center)
    axis_x = _normalize("axis_u", axis_u)
    outward = _normalize("outward_normal", _scale(
        _vector3("inward_normal", inward_normal), -1.0
    ))
    # 수치 오차가 있어도 X에 직교한 Y를 구성한다.
    axis_y = _normalize("outward_normal_orthogonal", _subtract(
        outward, _scale(axis_x, _dot(outward, axis_x))
    ))
    axis_z = _normalize("computed_axis_v", _cross(axis_x, axis_y))
    expected_axis_v = _normalize("axis_v", axis_v)
    if _dot(axis_z, expected_axis_v) < 1.0 - 1e-5:
        raise ValueError(
            "button frame 축이 오른손 좌표계를 이루지 않습니다: "
            f"x={axis_x}, outward={axis_y}, z={expected_axis_v}"
        )
    return position, _quaternion_from_basis(axis_x, axis_y, axis_z)


def controlled_link_goal_from_button_reference(
    button_world_pose: tuple,
    button_to_camera_reference: tuple,
    body_to_camera: tuple,
    body_to_controlled_link: tuple,
) -> tuple:
    """버튼 기준 구도를 보존하는 Cyclo controlled-link world pose.

    ``body_to_camera``는 Isaac PhysX tensor가 반환하는 fixed-joint 병합 body 기준이다.
    그 body frame은 Cyclo URDF의 동명 controlled-link frame과 같지 않을 수 있으므로
    ``body_to_controlled_link``를 마지막에 합성해 `/l_goal_move`의 좌표계로 변환한다.
    """
    camera_world_goal = compose_pose(button_world_pose, button_to_camera_reference)
    body_world_goal = compose_pose(camera_world_goal, inverse_pose(body_to_camera))
    return compose_pose(body_world_goal, body_to_controlled_link)


def pose_error(current_pose: tuple, goal_pose: tuple) -> tuple:
    """두 pose의 위치 오차(m)와 quaternion 부호 무관 자세 오차(deg)."""
    current_position = _vector3("current position", current_pose[0])
    goal_position = _vector3("goal position", goal_pose[0])
    position_error = math.sqrt(sum(
        (current_position[index] - goal_position[index]) ** 2
        for index in range(3)
    ))
    current_quaternion = _quaternion("current quaternion", current_pose[1])
    goal_quaternion = _quaternion("goal quaternion", goal_pose[1])
    dot = abs(sum(
        current_quaternion[index] * goal_quaternion[index]
        for index in range(4)
    ))
    orientation_error = math.degrees(2.0 * math.acos(min(1.0, dot)))
    return position_error, orientation_error
