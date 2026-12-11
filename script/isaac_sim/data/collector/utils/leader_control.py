#!/usr/bin/env python3
"""Pure leader command contract and three-module swerve control (SI units).

Packet: session, sequence, five source ages, 19 position targets, body vx/vy/wz.
Source ages are measured by the ROS adapter with a monotonic clock; the simulator
adds time since packet reception. A missing source has age -1 and is never applied.
"""
from dataclasses import dataclass, fields
import math

GROUPS = (
    tuple([f"arm_l_joint{i}" for i in range(1, 8)] + ["gripper_l_joint1"]),
    tuple([f"arm_r_joint{i}" for i in range(1, 8)] + ["gripper_r_joint1"]),
    ("head_joint1", "head_joint2"), ("lift_joint",),
)
JOINTS = sum(GROUPS, ())
TOPICS = (
    "/leader/joint_trajectory_command_broadcaster_left/joint_trajectory",
    "/leader/joint_trajectory_command_broadcaster_right/joint_trajectory",
    "/leader/joystick_controller_left/joint_trajectory",
    "/leader/joystick_controller_right/joint_trajectory",
)
SIDES = ("left", "right", "rear")
# ai_worker/ffw_bringup/config/ffw_sg2_rev1_follower hardware controller geometry.
MODULES = ((0.1371, 0.2554), (0.1371, -0.2554), (-0.2899, 0.0))
RADIUS = 0.0865
PACKET_SIZE = 29


@dataclass
class LeaderSpec:
    enabled: bool = False
    mobile: bool = False
    command_topic: str = "/isaac/leader/command"
    session_topic: str = "/isaac/leader/session"
    state_topic: str = "/isaac/joint_states"
    timeout: float = 0.5
    linear_limit: float = 0.3
    angular_limit: float = 0.6
    acceleration: float = 0.5
    angular_acceleration: float = 1.0
    joint_speed: float = 0.6
    lift_speed: float = 0.1
    steering_speed: float = 2.0
    alignment_tolerance: float = 0.12


def parse_leader_spec(data):
    if data is None:
        return LeaderSpec()
    if not isinstance(data, dict):
        raise ValueError("teleop.leader must be a mapping")
    unknown = set(data) - {f.name for f in fields(LeaderSpec)}
    if unknown:
        raise ValueError(f"Unknown teleop.leader settings: {sorted(unknown)}")
    spec = LeaderSpec(**data)
    for name in ("enabled", "mobile"):
        if not isinstance(getattr(spec, name), bool):
            raise ValueError(f"teleop.leader.{name} must be boolean")
    if spec.mobile and not spec.enabled:
        raise ValueError("teleop.leader.mobile requires enabled=true")
    topics = [spec.command_topic, spec.session_topic, spec.state_topic]
    if any(not isinstance(t, str) or not t.startswith('/') for t in topics) or len(set(topics)) != 3:
        raise ValueError("Leader topics must be distinct absolute ROS topic names")
    for name in ("timeout", "linear_limit", "angular_limit", "acceleration",
                 "angular_acceleration", "joint_speed", "lift_speed", "steering_speed",
                 "alignment_tolerance"):
        value = getattr(spec, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"teleop.leader.{name} must be finite and positive")
    return spec


def approach(current, target, step):
    return current + max(-step, min(step, target - current))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def swerve_targets(twist, current_angles, dt, steering_speed=2.0, tolerance=0.12, previous_targets=None):
    """Shortest feasible steering turn; all drives wait for measured alignment.

    Angles use finite +/- 2*pi URDF travel. Zero velocity retains steering.
    Returns steer position targets and drive angular velocities.
    """
    vx, vy, wz = twist
    if max(abs(v) for v in twist) < 1e-9:
        return list(current_angles), [0.0] * 3
    angles, speeds, aligned = [], [], True
    previous_targets = current_angles if previous_targets is None else previous_targets
    for (x, y), current, previous in zip(MODULES, current_angles, previous_targets):
        ux, uy = vx - wz*y, vy + wz*x
        speed = math.hypot(ux, uy) / RADIUS
        if speed < 1e-9:
            angles.append(current)
            speeds.append(0.0)
            continue
        heading = math.atan2(uy, ux)
        choices = [(heading + flip*math.pi + turns*2*math.pi, sign*speed)
                   for flip, sign in ((0, 1), (1, -1)) for turns in range(-2, 3)]
        choices = [(a, s) for a, s in choices if -6.28 <= a <= 6.28]
        target, speed = min(choices, key=lambda item: abs(item[0]-current))
        aligned = aligned and abs(target-current) <= tolerance
        angles.append(approach(previous, target, steering_speed*dt))
        speeds.append(speed)
    return angles, speeds if aligned else [0.0]*3


class CommandState:
    """Session-scoped command cache; replayed packets never refresh the watchdog."""
    def __init__(self, spec, session):
        self.spec = spec
        self.reset(session)

    def reset(self, session):
        self.session = session
        self.sequence = -1
        self.received_at = None
        self.packet = None
        self.twist = [0.0]*3

    def receive(self, packet, now):
        if len(packet) != PACKET_SIZE or not all(math.isfinite(v) for v in packet):
            return False
        if packet[0] != self.session or packet[1] != int(packet[1]) or packet[1] <= self.sequence:
            return False
        if any(age < 0 and age != -1 for age in packet[2:7]):
            return False
        self.packet = list(packet)
        self.sequence = packet[1]
        self.received_at = now
        return True

    def fresh(self, group, now):
        if self.packet is None or self.received_at is None:
            return False
        age = self.packet[2+group]
        return age >= 0 and age + max(0.0, now-self.received_at) < self.spec.timeout

    def upper_targets(self, previous, limits, dt, now):
        result = list(previous)
        offset = 0
        for group, names in enumerate(GROUPS):
            if self.fresh(group, now):
                for index, name in enumerate(names, offset):
                    lower, upper = limits[name]
                    target = max(lower, min(upper, self.packet[7+index]))
                    speed = self.spec.lift_speed if name == 'lift_joint' else self.spec.joint_speed
                    result[index] = approach(result[index], target, speed*dt)
            offset += len(names)
        return result

    def mobile_target(self, dt, now):
        if not self.spec.mobile or not self.fresh(4, now):
            self.twist = [0.0]*3
            return self.twist.copy()
        target = list(self.packet[26:29])
        norm = math.hypot(*target[:2])
        if norm > self.spec.linear_limit:
            target[:2] = [v*self.spec.linear_limit/norm for v in target[:2]]
        target[2] = max(-self.spec.angular_limit, min(self.spec.angular_limit, target[2]))
        self.twist = [approach(old, new, dt*(self.spec.angular_acceleration if i == 2 else self.spec.acceleration))
                      for i, (old, new) in enumerate(zip(self.twist, target))]
        return self.twist.copy()
