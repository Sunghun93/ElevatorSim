#!/usr/bin/env python3
"""ROS Python process: real LG2 leader -> session-scoped Isaac teleop packets.

Run with system ROS Python, not Isaac's bundled Python. It also returns the
simulator's measured upper-body state to the leader's /joint_states input.
"""
import argparse
from pathlib import Path
import sys
import time
import math

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils'))
from leader_control import GROUPS, JOINTS, TOPICS, parse_leader_spec


class LeaderCache:
    def __init__(self):
        self.session = None
        self.groups = {}
        self.velocity = None

    def set_session(self, session):
        if not math.isfinite(session) or session <= 0 or session != int(session):
            return False
        if session != self.session:
            self.session = session
            self.groups.clear()
            self.velocity = None
            return True
        return False

    def trajectory(self, group, names, values, now):
        if self.session is None or len(names) != len(values) or len(set(names)) != len(names):
            return False
        mapping = dict(zip(names, values))
        if set(mapping) != set(GROUPS[group]) or not all(math.isfinite(v) for v in values):
            return False
        self.groups[group] = ([mapping[n] for n in GROUPS[group]], now)
        return True

    def packet(self, sequence, now):
        ages, positions = [], []
        for group, names in enumerate(GROUPS):
            values, received = self.groups.get(group, ([0.0]*len(names), None))
            positions.extend(values)
            ages.append(-1.0 if received is None else max(0.0, now-received))
        values, received = self.velocity or ([0.0]*3, None)
        ages.append(-1.0 if received is None else max(0.0, now-received))
        return [float(self.session), float(sequence), *ages, *positions, *values]


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Float64MultiArray

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1]/'collector.yaml'))
    args, ros_args = parser.parse_known_args()
    with open(args.config, encoding='utf-8') as handle:
        data = yaml.safe_load(handle)
    spec = parse_leader_spec((data.get('teleop') or {}).get('leader'))
    if not spec.enabled:
        parser.error('teleop.leader.enabled must be true')

    class Adapter(Node):
        def __init__(self):
            super().__init__('isaac_leader_teleop_adapter')
            self.cache = LeaderCache()
            self.sequence = time.time_ns() // 1000
            self.last_state = None
            self.last_diagnostic = 0.0
            self.publisher = self.create_publisher(Float64MultiArray, spec.command_topic, 10)
            self.states = self.create_publisher(JointState, '/joint_states', 10)
            self.subs = [self.create_subscription(Float64MultiArray, spec.session_topic, self.session, 10),
                         self.create_subscription(JointState, spec.state_topic, self.state, qos_profile_sensor_data),
                         self.create_subscription(Twist, '/cmd_vel', self.velocity, 10)]
            for group, topic in enumerate(TOPICS):
                self.subs.append(self.create_subscription(JointTrajectory, topic,
                    lambda msg, group=group: self.trajectory(group, msg), 10))
            self.timer = self.create_timer(1/60, self.tick)
            self.get_logger().info(f'Leader -> {spec.command_topic}; {spec.state_topic} -> /joint_states')

        def session(self, msg):
            if len(msg.data) == 1 and self.cache.set_session(msg.data[0]):
                self.last_state = None
                self.get_logger().info(f'New Isaac session {self.cache.session:g}; cleared all commands')

        def state(self, msg):
            if len(msg.position) != len(msg.name) or len(set(msg.name)) != len(msg.name):
                return
            mapping = {name: i for i, name in enumerate(msg.name)}
            if any(name not in mapping for name in JOINTS):
                return
            indices = [mapping[n] for n in JOINTS]
            positions = [msg.position[i] for i in indices]
            if not all(math.isfinite(v) for v in positions):
                return
            out = JointState()
            out.header = msg.header
            out.name = list(JOINTS)
            out.position = positions
            if len(msg.velocity) == len(msg.name):
                out.velocity = [msg.velocity[i] for i in indices]
            self.states.publish(out)
            self.last_state = time.monotonic()

        def trajectory(self, group, msg):
            if msg.points and not self.cache.trajectory(group, list(msg.joint_names), list(msg.points[-1].positions), time.monotonic()):
                self.get_logger().debug(f'Ignored invalid/uninitialized leader group {group}')

        def velocity(self, msg):
            values = [msg.linear.x, msg.linear.y, msg.angular.z]
            if self.cache.session is not None and all(math.isfinite(v) for v in values):
                self.cache.velocity = (values, time.monotonic())

        def tick(self):
            now = time.monotonic()
            if self.cache.session is None:
                if now-self.last_diagnostic > 5:
                    self.get_logger().info(f'Waiting for Isaac session on {spec.session_topic}')
                    self.last_diagnostic = now
                return
            self.sequence += 1
            packet = self.cache.packet(self.sequence, now)
            if self.last_state is None or now-self.last_state >= spec.timeout:
                packet[2:7] = [-1.0]*5
            out = Float64MultiArray()
            out.data = packet
            self.publisher.publish(out)
            if now-self.last_diagnostic > 5:
                missing = [TOPICS[i] for i in range(4) if packet[2+i] < 0 or packet[2+i] >= spec.timeout]
                if missing:
                    self.get_logger().info(f'Waiting/stale leader sources: {missing}')
                self.last_diagnostic = now

    rclpy.init(args=ros_args)
    node = Adapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
