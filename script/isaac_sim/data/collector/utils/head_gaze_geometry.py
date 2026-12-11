"""Pure geometry for the FFW two-joint head observation controller.

The solver predicts candidate ``head_link2`` poses from the current live
``head_link1``/``head_link2`` poses and measured joint values. This avoids
assuming that an authored USD world transform follows a moving articulation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]


@dataclass(frozen=True)
class HeadGazeSolution:
    joint_positions: tuple[float, float]
    optical_angle_deg: float
    camera_pose: Pose


def _add(left, right):
    return tuple(left[index] + right[index] for index in range(3))


def _sub(left, right):
    return tuple(left[index] - right[index] for index in range(3))


def _scale(vector, scalar):
    return tuple(value * scalar for value in vector)


def _norm(vector):
    return math.sqrt(sum(value * value for value in vector))


def _dot(left, right):
    return sum(left[index] * right[index] for index in range(3))


def _quat_normalize(quaternion):
    norm = math.sqrt(sum(value * value for value in quaternion))
    if norm < 1e-12:
        raise ValueError("quaternion은 영벡터일 수 없습니다")
    return tuple(value / norm for value in quaternion)


def _quat_mul(left, right):
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def _quat_inverse(quaternion):
    w, x, y, z = _quat_normalize(quaternion)
    return (w, -x, -y, -z)


def _quat_rotate(quaternion, vector):
    pure = (0.0, float(vector[0]), float(vector[1]), float(vector[2]))
    rotated = _quat_mul(
        _quat_mul(_quat_normalize(quaternion), pure),
        _quat_inverse(quaternion),
    )
    return (rotated[1], rotated[2], rotated[3])


def _axis_angle(axis, angle):
    half = angle * 0.5
    sine = math.sin(half)
    return _quat_normalize(
        (
            math.cos(half),
            axis[0] * sine,
            axis[1] * sine,
            axis[2] * sine,
        )
    )


def compose_pose(parent: Pose, child: Pose) -> Pose:
    parent_position, parent_quaternion = parent
    child_position, child_quaternion = child
    return (
        _add(parent_position, _quat_rotate(parent_quaternion, child_position)),
        _quat_normalize(_quat_mul(parent_quaternion, child_quaternion)),
    )


def inverse_pose(pose: Pose) -> Pose:
    position, quaternion = pose
    inverse_quaternion = _quat_inverse(quaternion)
    return (
        _quat_rotate(inverse_quaternion, _scale(position, -1.0)),
        inverse_quaternion,
    )


def relative_pose(parent: Pose, child: Pose) -> Pose:
    return compose_pose(inverse_pose(parent), child)


def recover_head_chain(
    head1_pose: Pose,
    head2_pose: Pose,
    current_joint_positions,
) -> tuple[Pose, Pose]:
    """Recover fixed joint-origin transforms from live body poses.

    ``head_joint1`` rotates about local Y and ``head_joint2`` about local Z.
    The returned values are world→joint1-origin and head1→joint2-origin.
    """
    joint1, joint2 = (float(value) for value in current_joint_positions)
    joint1_origin = compose_pose(
        head1_pose,
        ((0.0, 0.0, 0.0), _axis_angle((0.0, 1.0, 0.0), -joint1)),
    )
    head1_to_head2 = relative_pose(head1_pose, head2_pose)
    joint2_origin = compose_pose(
        head1_to_head2,
        ((0.0, 0.0, 0.0), _axis_angle((0.0, 0.0, 1.0), -joint2)),
    )
    return joint1_origin, joint2_origin


def predict_head2_pose(
    joint1_origin: Pose,
    joint2_origin: Pose,
    joint_positions,
) -> Pose:
    joint1, joint2 = (float(value) for value in joint_positions)
    head1_pose = compose_pose(
        joint1_origin,
        ((0.0, 0.0, 0.0), _axis_angle((0.0, 1.0, 0.0), joint1)),
    )
    return compose_pose(
        compose_pose(head1_pose, joint2_origin),
        ((0.0, 0.0, 0.0), _axis_angle((0.0, 0.0, 1.0), joint2)),
    )


def optical_angle_deg(camera_pose: Pose, target_position) -> float:
    camera_position, camera_quaternion = camera_pose
    delta = _sub(target_position, camera_position)
    distance = _norm(delta)
    if distance < 1e-9:
        return 180.0
    direction = _scale(delta, 1.0 / distance)
    forward = _quat_rotate(camera_quaternion, (1.0, 0.0, 0.0))
    cosine = max(-1.0, min(1.0, _dot(forward, direction)))
    return math.degrees(math.acos(cosine))


def solve_head_gaze(
    *,
    head1_pose: Pose,
    head2_pose: Pose,
    current_joint_positions,
    head2_to_camera: Pose,
    target_position,
    joint_limits,
    coarse_steps: int = 33,
    refinement_steps: int = 4,
) -> HeadGazeSolution:
    """Bounded deterministic search for the lowest optical-axis error."""
    if coarse_steps < 3:
        raise ValueError("coarse_steps는 3 이상이어야 합니다")
    limits = tuple((float(low), float(high)) for low, high in joint_limits)
    if len(limits) != 2 or any(high <= low for low, high in limits):
        raise ValueError(f"head joint_limits가 잘못됐습니다: {joint_limits}")
    joint1_origin, joint2_origin = recover_head_chain(
        head1_pose, head2_pose, current_joint_positions
    )

    def evaluate(joint1, joint2):
        candidate_head2 = predict_head2_pose(
            joint1_origin, joint2_origin, (joint1, joint2)
        )
        camera_pose = compose_pose(candidate_head2, head2_to_camera)
        return optical_angle_deg(camera_pose, target_position), camera_pose

    best = None
    for index1 in range(coarse_steps):
        joint1 = limits[0][0] + (
            (limits[0][1] - limits[0][0]) * index1 / (coarse_steps - 1)
        )
        for index2 in range(coarse_steps):
            joint2 = limits[1][0] + (
                (limits[1][1] - limits[1][0]) * index2 / (coarse_steps - 1)
            )
            angle, camera_pose = evaluate(joint1, joint2)
            candidate = (angle, joint1, joint2, camera_pose)
            if best is None or candidate[:3] < best[:3]:
                best = candidate

    step_sizes = [
        (limits[index][1] - limits[index][0]) / (coarse_steps - 1)
        for index in range(2)
    ]
    for _ in range(refinement_steps):
        step_sizes = [step * 0.5 for step in step_sizes]
        center1, center2 = best[1], best[2]
        for delta1 in (-step_sizes[0], 0.0, step_sizes[0]):
            joint1 = max(limits[0][0], min(limits[0][1], center1 + delta1))
            for delta2 in (-step_sizes[1], 0.0, step_sizes[1]):
                joint2 = max(
                    limits[1][0], min(limits[1][1], center2 + delta2)
                )
                angle, camera_pose = evaluate(joint1, joint2)
                candidate = (angle, joint1, joint2, camera_pose)
                if candidate[:3] < best[:3]:
                    best = candidate

    return HeadGazeSolution(
        joint_positions=(best[1], best[2]),
        optical_angle_deg=best[0],
        camera_pose=best[3],
    )


def project_target(camera_pose: Pose, target_position, intrinsics):
    """Project a world point using the collector's +X-forward camera frame."""
    camera_position, camera_quaternion = camera_pose
    target_camera = _quat_rotate(
        _quat_inverse(camera_quaternion),
        _sub(target_position, camera_position),
    )
    depth = target_camera[0]
    if depth <= 1e-9:
        return None
    fx, fy, cx, cy = (float(value) for value in intrinsics)
    return (
        cx - fx * target_camera[1] / depth,
        cy - fy * target_camera[2] / depth,
        depth,
    )
